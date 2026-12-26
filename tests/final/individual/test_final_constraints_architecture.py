"""Constraints 9 to 13: retrievers, chunkers, store, services and cache.

Project names to import (added by the work agent): AddVectorsInput,
AnswerDatasetInput, AnswerService, Bm25Retriever, Cache, Chunk,
ChunkerMachine, ChunkTextInput, GetSearchInput, HybridRetriever,
IndexBuilder, IndexInput, LoadVersionInput, MinimalSource, PutSearchInput,
RunLog, SaveVersionInput, SearchInput, SearchService, SemanticRetriever,
StoreKeeper, INDEXED_EXTENSIONS.
"""
import ast
import errno
import hashlib
import inspect
import os
import re
import signal
import threading
import time
from typing import Any, Dict, List

import pytest
from pydantic import ValidationError

from final_helpers import (
    CMAKE_TEXT, CONFIG_TEXT, CORPUS, LORA_MD, LORA_TEXT, SCHEDULER_TEXT,
    FakeGenerator, Finished, Started, Workspace, imported_names,
    plain_strings, results, source, src_trees)
from src.cache.cache import Cache
from src.indexing.chunking.registry import ChunkerMachine
from src.indexing.index_builder import IndexBuilder
from src.logs.run_log import RunLog
from src.retrieval.bm25_retriever import Bm25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.services.answer_service import AnswerService
from src.services.search_service import SearchService
from src.shared.defaults import INDEXED_EXTENSIONS
from src.shared.models import (
    AddVectorsInput,
    AnswerDatasetInput,
    Chunk,
    ChunkTextInput,
    GetSearchInput,
    IndexInput,
    LoadVersionInput,
    MinimalSource,
    PutSearchInput,
    SaveVersionInput,
    SearchInput,
)
from src.store.storekeeper import StoreKeeper

RETRIEVERS: str = r"\b(Bm25Retriever|SemanticRetriever|HybridRetriever)\b"
STORE: str = "data/processed"


# Constraint 9: one retriever interface.

@pytest.mark.row("constraints", 9)
def test_the_three_retrievers_share_search() -> None:
    """Constraints 9: search(query, k), with the same signature."""
    for kind in (Bm25Retriever, SemanticRetriever, HybridRetriever):
        names: List[str] = list(inspect.signature(kind.search).parameters)
        assert names == ["self", "query", "k"]


@pytest.mark.row("constraints", 9)
def test_only_the_factory_names_a_concrete_retriever() -> None:
    """Constraints 9: outside their files, one single file names them."""
    naming: List[str] = [
        path for path, tree in src_trees().items()
        if not re.search(r"_retriever\.py$", path)
        and re.search(RETRIEVERS, " ".join(imported_names(tree)))]
    assert len(naming) == 1


@pytest.mark.row("constraints", 9)
@pytest.mark.parametrize("method", ["lexical", "semantic", "hybrid"])
def test_every_method_returns_minimal_sources(
        indexed: Workspace, method: str) -> None:
    """Constraints 9: the caller never sees which one ran."""
    found = SearchService(RunLog("logs", "search")).search(SearchInput(
        k=2, query="adapter slots", method=method,
        processed_dir=STORE)).sources
    assert [type(one) for one in found] == [MinimalSource] * 2


# Constraint 10: one chunker per file type.

def _cut(name: str, text: str, size: int = 2000) -> List[Chunk]:
    """Cut one file of the corpus."""
    return ChunkerMachine().chunk_text(ChunkTextInput(
        text=text, file_path=f"{CORPUS}/{name}", max_chunk_size=size))


@pytest.mark.row("constraints", 10)
def test_only_three_extensions_are_indexed() -> None:
    """Constraints 10: exactly .py, .md and .txt."""
    assert sorted(INDEXED_EXTENSIONS) == [".md", ".py", ".txt"]


@pytest.mark.row("constraints", 10)
@pytest.mark.parametrize("name", [
    "setup.cfg", "docs/index.rst", "vllm/config.PY", "Dockerfile"])
def test_another_extension_has_no_chunker(name: str) -> None:
    """Spec point 4.1 case 3: only the whitelist is accepted."""
    with pytest.raises(ValidationError):
        _cut(name, "adapter")


@pytest.mark.row("constraints", 10)
def test_the_indexer_has_no_branch_on_the_extension() -> None:
    """Constraints 10: extensions only in the chunkers and defaults."""
    branches: List[str] = [
        path for path, tree in src_trees().items()
        if not re.search(r"shared/defaults\.py$|indexing/chunking/", path)
        and {".py", ".md", ".txt"} & set(plain_strings(tree))]
    assert branches == []


LONG_LINE: str = "x = [" + ", ".join(str(n) for n in range(1500)) + "]\n"
TEXTS: List[Any] = [
    ("vllm/config.py", CONFIG_TEXT),
    ("vllm/core/scheduler.py", SCHEDULER_TEXT.replace("\n", "\r\n")),
    ("vllm/broken.py", "def adapter(:\n    return 'half\n" * 30),
    ("vllm/table.py", LONG_LINE),
    ("vllm/python2.py", "print 'adapter'\n"),
    ("vllm/tabs.py", "class A:\n\tdef f(self):\n\t\treturn 1\n" * 9),
    ("vllm/bom.py", "\ufeffimport os\n\n\ndef a() -> None:\n    pass\n"),
    ("vllm/emoji.py", 'NAME = "🚀 vLLM é 中文"\n\n\ndef go():\n    """🚀"""\n'),
    ("requirements/cpu.txt", "torch==2.7.0\n" * 400),
    ("requirements/one_line.txt", "adapter " * 900),
]


@pytest.mark.row("constraints", 10)
@pytest.mark.parametrize("size", [1, 60, 2000])
@pytest.mark.parametrize("name, text", TEXTS)
def test_every_chunk_is_an_exact_slice_that_fits(
        name: str, text: str, size: int) -> None:
    """Spec point 4.1 case 4: positions match the file, within size."""
    chunks: List[Chunk] = _cut(name, text, size)
    assert chunks
    for chunk in chunks:
        first: int = chunk.source.first_character_index
        last: int = chunk.source.last_character_index
        assert chunk.text == text[first:last]
        assert 1 <= last - first <= size


@pytest.mark.row("constraints", 10)
@pytest.mark.parametrize("size", [1, 60, 2000])
@pytest.mark.parametrize("name, text", TEXTS)
def test_no_character_of_a_file_is_lost(
        name: str, text: str, size: int) -> None:
    """Block chunkers: only spaces and line breaks may be left out."""
    covered: List[bool] = [False] * len(text)
    for chunk in _cut(name, text, size):
        for place in range(chunk.source.first_character_index,
                           chunk.source.last_character_index):
            covered[place] = True
    lost: List[str] = [text[place] for place, seen in enumerate(covered)
                       if not seen and text[place] not in " \t\r\n"]
    assert lost == []


@pytest.mark.row("constraints", 10)
@pytest.mark.parametrize("name", ["a.py", "a.md", "a.txt",
                                  "CMakeLists.txt"])
@pytest.mark.parametrize("text", ["", " ", "\n\n\n", "\r\n\t \r\n"])
def test_a_blank_file_gives_no_chunk(name: str, text: str) -> None:
    """Spec point 4.1 case 5: never an empty chunk."""
    assert _cut(name, text) == []


@pytest.mark.row("constraints", 10)
@pytest.mark.parametrize("text", [
    "```python\nllm = LLM(model)\n", "# " + "LoRA " * 700,
    "| flag | value |\n|---|---|\n" + "| --max-loras | 1 |\n" * 300,
    "# A\n## B\n### C\n", "!!! note\n    adapter\n" * 200,
    "text without any title " * 200, "~~~\n```\n~~~\nend\n"])
def test_an_odd_markdown_never_breaks_the_chunker(text: str) -> None:
    """Block chunkers: open fences, huge tables, only titles."""
    for chunk in _cut("docs/odd.md", text, 300):
        assert 1 <= len(chunk.text) <= 300


@pytest.mark.row("constraints", 10)
def test_each_type_has_its_own_logic() -> None:
    """Constraints 10: the header says where a cut piece belongs."""
    code: List[Any] = [one.header for one in _cut(
        "vllm/config.py", CONFIG_TEXT, 150)]
    page: List[Any] = [one.header for one in _cut(
        "docs/lora.md", LORA_TEXT, 150)]
    plain: List[Any] = [one.header for one in _cut(
        "requirements/cpu.txt", CMAKE_TEXT, 150)]
    assert any("class LoRAConfig" in (header or "") for header in code)
    assert any("belongs to: " in (header or "") for header in page)
    assert set(plain) == {None}


# Constraint 11: the versioned store.

def _build(size: int = 2000) -> str:
    """Index the current folder and return the version left active."""
    version: str = IndexBuilder().build(IndexInput(
        raw_dir="data/raw", max_chunk_size=size, processed_dir=STORE,
        log_dir="logs")).version
    return version


def _versions(work: Workspace) -> List[str]:
    """Return the folders of the store that hold a version."""
    return sorted(path.name for path in work.processed.glob("v*"))


@pytest.mark.row("constraints", 11)
def test_two_sizes_of_one_corpus_live_together(indexed: Workspace) -> None:
    """Spec point 4.1 case 13: v1_2000 stays next to v1_1000."""
    assert _build(1000) == "v1_1000"
    assert _versions(indexed) == ["v1_1000", "v1_2000"]


@pytest.mark.row("constraints", 11)
def test_going_back_to_a_size_only_activates_it(indexed: Workspace) -> None:
    """Spec point 4.1 case 16: nothing is written again."""
    before: int = (indexed.processed / "v1_2000/chunks.json"
                   ).stat().st_mtime_ns
    _build(1000)
    assert _build(2000) == "v1_2000"
    assert indexed.active() == "v1_2000"
    assert (indexed.processed / "v1_2000/chunks.json"
            ).stat().st_mtime_ns == before


@pytest.mark.row("constraints", 11)
def test_a_new_corpus_deletes_every_old_version(indexed: Workspace) -> None:
    """Spec point 4.1 case 13: both sizes of the old corpus go."""
    _build(1000)
    indexed.write(LORA_MD, LORA_TEXT + "\nNew.\n")
    assert _build(1000) == "v2_1000"
    assert _versions(indexed) == ["v2_1000"]


@pytest.mark.row("constraints", 11)
def test_kill_9_on_index_leaves_a_usable_version(
        indexed: Workspace) -> None:
    """Constraints 11: killed while it writes, search still works."""
    indexed.write_many_modules(150)
    started: Started = indexed.start("index")
    while (started.process.poll() is None
           and not (indexed.processed / "v_writing").exists()):
        time.sleep(0.001)
    started.process.send_signal(signal.SIGKILL)
    started.finish()
    assert indexed.active() in ("v1_2000", "v2_2000")
    assert indexed.search("adapter slots", 1)


@pytest.mark.row("constraints", 11)
def test_the_next_index_removes_the_leftovers(indexed: Workspace) -> None:
    """Spec point 4.1 case 9: what a dead run left is removed."""
    leftover = indexed.processed / "v_writing"
    leftover.mkdir()
    (leftover / "chunks.json").write_text("{")
    (indexed.processed / "ACTIVE.tmp").write_text("v9_")
    (indexed.processed / "v1_2000/vectors.npy.tmp").write_bytes(b"\x93")
    indexed.write(LORA_MD, LORA_TEXT + "\nNew.\n")
    _build()
    indexed.stop_background()
    names: List[str] = [
        path.name for path in indexed.processed.rglob("*")]
    assert not {"v_writing", "ACTIVE.tmp"} & set(names)


@pytest.mark.row("constraints", 11)
def test_kill_9_on_the_background_leaves_no_partial_embeddings(
        fresh: Workspace) -> None:
    """Constraints 11: the version stays lexical only, and complete."""
    assert fresh.index().returncode == 0
    assert fresh.stop_background()
    assert not fresh.vectors_file().exists()
    assert fresh.search("adapter slots", 1)


@pytest.mark.row("constraints", 11)
def test_an_up_to_date_index_starts_the_embeddings_again(
        fresh: Workspace) -> None:
    """Spec point 4.1 case 17: after the death of the background."""
    fresh.index()
    fresh.stop_background()
    done: Finished = fresh.index()
    assert "index already up to date: v1_2000" in done.stdout
    fresh.wait_vectors()


@pytest.mark.row("constraints", 11)
def test_a_new_index_stops_the_old_background(fresh: Workspace) -> None:
    """Spec point 4.1 case 17: it runs only for the active version."""
    fresh.index()
    old = fresh.background_pid()
    assert fresh.index(1000).returncode == 0
    assert fresh.background_pid() != old
    fresh.wait_vectors()
    assert fresh.active() == "v1_1000"


@pytest.mark.row("constraints", 11)
def test_a_full_disk_keeps_the_previous_version(
        indexed: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spec point 4.1 case 7: ENOSPC when the version is activated."""
    real = os.replace

    def full_disk(origin: Any, target: Any, **options: Any) -> None:
        """Fail only for the pointer file."""
        if str(target).endswith("ACTIVE"):
            raise OSError(errno.ENOSPC, "No space left on device")
        real(origin, target, **options)

    indexed.write(LORA_MD, LORA_TEXT + "\nNew.\n")
    monkeypatch.setattr(os, "replace", full_disk)
    with pytest.raises(OSError):
        _build()
    assert indexed.active() == "v1_2000"
    assert not (indexed.processed / "v_writing").exists()


@pytest.mark.row("constraints", 11)
@pytest.mark.parametrize("name, content", [
    ("chunks.json", b"{"), ("bm25.json", b""), ("settings.json", b"null"),
    ("chunks.json", b"\xff\xfe")])
def test_a_damaged_version_is_built_again(
        indexed: Workspace, name: str, content: bytes) -> None:
    """Spec point 4.1 case 14: a warning and a full rebuild."""
    (indexed.processed / "v1_2000" / name).write_bytes(content)
    done: Finished = indexed.index()
    assert done.returncode == 0, done.stderr
    assert "warning: " in done.stderr
    assert "0 copied" in done.stdout
    assert indexed.search("adapter slots", 1)


@pytest.mark.row("constraints", 11)
@pytest.mark.parametrize("pointer", ["", "v7_2000", "../v1_2000", "ACTIVE"])
def test_a_damaged_pointer_is_repaired_by_index(
        indexed: Workspace, pointer: str) -> None:
    """Spec point 4.1 case 14: the pointer names no real version."""
    (indexed.processed / "ACTIVE").write_text(pointer)
    done: Finished = indexed.index()
    assert done.returncode == 0, done.stderr
    assert re.fullmatch(r"v\d+_2000", indexed.active())
    assert indexed.search("adapter slots", 1)


@pytest.mark.row("constraints", 11)
def test_incomplete_embeddings_are_never_added(indexed: Workspace) -> None:
    """Constraints 11: one entry per chunk or nothing is written."""
    data = StoreKeeper().load_version(
        LoadVersionInput(processed_dir=STORE)).data
    assert data is not None and data.vectors is not None
    indexed.vectors_file().unlink()
    partial: Dict[str, Any] = dict(data.vectors)
    partial.pop(LORA_MD)
    with pytest.raises(ValueError):
        StoreKeeper().add_vectors(AddVectorsInput(
            processed_dir=STORE, version="v1_2000", vectors=partial))
    assert not indexed.vectors_file().exists()


@pytest.mark.row("constraints", 11)
def test_the_stored_hash_is_the_sha256_of_the_file(
        indexed: Workspace) -> None:
    """Constraints 11: SHA-256 of the raw bytes of every file."""
    data = StoreKeeper().load_version(
        LoadVersionInput(processed_dir=STORE)).data
    assert data is not None
    for path, (stored, _) in data.chunks.items():
        raw: bytes = (indexed.root / path).read_bytes()
        assert stored == hashlib.sha256(raw).hexdigest()


@pytest.mark.row("constraints", 11)
def test_two_processed_folders_are_two_stores(indexed: Workspace) -> None:
    """Spec point 4: each processed folder has its own active version."""
    done: Finished = indexed.cli(
        "index", "--max_chunk_size", "500", "--processed_dir", "other")
    assert done.returncode == 0, done.stderr
    assert (indexed.root / "other/ACTIVE").read_text().strip() == "v1_500"
    assert indexed.active() == "v1_2000"
    other: Workspace = Workspace(indexed.root)
    other.processed = indexed.root / "other"
    other.stop_background()


# Constraint 12: one service layer.

@pytest.mark.row("constraints", 12)
def test_the_wrappers_import_no_inner_piece() -> None:
    """Constraints 12: no retriever, chunker or generator."""
    inner: List[str] = [
        f"{path}: {name}" for path, tree in src_trees().items()
        if path == "src/__main__.py" or path.startswith("src/api/")
        for name in imported_names(tree)
        if re.search(r"src\.(retrieval|indexing\.chunking"
                     r"|indexing\.embedder|services\.generator)", name)]
    assert inner == []


@pytest.mark.row("constraints", 12)
def test_the_services_never_print() -> None:
    """Constraints 12: the wrappers print, the services return."""
    printing: List[str] = [
        path for path, tree in src_trees().items()
        if path.startswith(("src/services/", "src/retrieval/",
                            "src/indexing/", "src/store/"))
        and "Name(id='print'" in ast.dump(tree)]
    assert printing == []


# Constraint 13: the cache by index version.

def _put(cache: Cache, version: str = "v1_2000", k: int = 1) -> bool:
    """Store one search result."""
    stored: bool = cache.put_search(PutSearchInput(
        processed_dir=STORE, method="lexical", query="adapter", k=k,
        version=version, sources=[MinimalSource(**source(LORA_MD, 0, 9))]
    )).stored
    return stored


def _get(cache: Cache, **changes: Any) -> Any:
    """Read the result stored by _put, with some keys changed."""
    keys: Dict[str, Any] = {
        "processed_dir": STORE, "method": "lexical", "query": "adapter",
        "k": 1, **changes}
    return cache.get_search(GetSearchInput(**keys)).sources


@pytest.mark.row("constraints", 13)
@pytest.mark.parametrize("changes, found", [
    ({}, True), ({"k": 2}, False), ({"method": "hybrid"}, False),
    ({"query": "adapters"}, False), ({"query": "adapter "}, False)])
def test_the_key_is_method_query_and_k(
        indexed: Workspace, changes: Dict[str, Any], found: bool) -> None:
    """Constraints 13: only the very same query is a hit."""
    cache: Cache = Cache(StoreKeeper(), RunLog("logs", "search"))
    assert _put(cache)
    assert (_get(cache, **changes) is not None) == found


@pytest.mark.row("constraints", 13)
def test_a_result_of_an_old_version_is_not_stored(
        indexed: Workspace) -> None:
    """Constraints 13: index ended while the old result was computed."""
    cache: Cache = Cache(StoreKeeper(), RunLog("logs", "search"))
    assert _put(cache, version="v0_2000") is False
    assert _get(cache) is None


@pytest.mark.row("constraints", 13)
def test_the_entries_of_deleted_versions_are_removed(
        indexed: Workspace) -> None:
    """Constraints 13: after indexing again only v2_2000 is left."""
    indexed.search("adapter", 1)
    indexed.write(LORA_MD, LORA_TEXT + "\nNew.\n")
    assert indexed.index().returncode == 0
    indexed.search("adapter", 1)
    folders: List[str] = [
        path.name for path in (indexed.processed / "cache").iterdir()]
    assert folders == ["v2_2000"]


@pytest.mark.row("constraints", 13)
def test_an_index_without_changes_keeps_the_cache(
        indexed: Workspace) -> None:
    """Spec point 4.1 case 16: the cache keeps serving."""
    indexed.search("adapter", 1)
    assert indexed.index().returncode == 0
    indexed.search("adapter", 1)
    assert "served from cache: v1_2000" in indexed.messages("search")


@pytest.mark.row("constraints", 13)
def test_several_threads_can_store_the_same_result(
        indexed: Workspace) -> None:
    """Constraints 13: simultaneous requests of the server."""
    cache: Cache = Cache(StoreKeeper(), RunLog("logs", "search"))
    threads: List[threading.Thread] = [
        threading.Thread(target=_put, args=(cache,)) for _ in range(8)]
    for one in threads:
        one.start()
    for one in threads:
        one.join()
    assert [one.file_path for one in _get(cache)] == [LORA_MD]


@pytest.mark.row("constraints", 13)
def test_the_model_is_loaded_once_for_a_whole_dataset(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Constraints 13: 20 questions, one single load."""
    raw: bytes = (indexed.root / LORA_MD).read_bytes()
    path: str = indexed.write_json("in/found.json", results(
        {f"q{number}": [source(LORA_MD, number, 200)]
         for number in range(20)},
        file_hashes={LORA_MD: hashlib.sha256(raw).hexdigest()}))
    AnswerService(RunLog("logs", "answer_dataset")).answer_dataset(
        AnswerDatasetInput(student_search_results_path=path,
                           save_directory="out"))
    assert (generator.loads, len(generator.prompts)) == (1, 20)


@pytest.mark.row("constraints", 13)
def test_the_index_is_loaded_once_per_process(indexed: Workspace) -> None:
    """Constraints 13: a second load returns the same object."""
    keeper: StoreKeeper = StoreKeeper()
    data: LoadVersionInput = LoadVersionInput(processed_dir=STORE)
    assert keeper.load_version(data).data is keeper.load_version(data).data
