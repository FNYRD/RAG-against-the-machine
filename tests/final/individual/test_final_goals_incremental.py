"""Goal 6: a new index run only reprocesses new or changed files.

Project names to import (added by the work agent): IndexBuilder,
IndexInput, IndexOutput, LoadVersionInput, StoreKeeper, VersionData.
"""
import os
from typing import Dict

import numpy as np
import pytest

from final_helpers import (
    CORPUS, LORA_MD, LORA_TEXT, MINI_FILES, SCHEDULER_PY, SCHEDULER_TEXT,
    Finished, Workspace)
from src.indexing.index_builder import IndexBuilder
from src.shared.models import (
    IndexInput,
    IndexOutput,
    LoadVersionInput,
    VersionData,
)
from src.store.storekeeper import StoreKeeper

TOTAL: int = len(MINI_FILES)


def _build(size: int = 2000) -> IndexOutput:
    """Index the workspace of the current folder."""
    return IndexBuilder().build(IndexInput(
        raw_dir="data/raw", max_chunk_size=size,
        processed_dir="data/processed", log_dir="logs"))


def _load() -> VersionData:
    """Read the active version from disk."""
    data = StoreKeeper().load_version(
        LoadVersionInput(processed_dir="data/processed")).data
    assert data is not None
    return data


@pytest.mark.row("goals", 6)
def test_one_changed_file_is_the_only_one_reprocessed(
        indexed: Workspace) -> None:
    """Goals 6: change one file, 1 reprocessed and the rest copied."""
    indexed.write(LORA_MD, LORA_TEXT + "\nMultiple adapters share it.\n")
    built: IndexOutput = _build()
    assert (built.reprocessed, built.copied) == (1, TOTAL - 1)


@pytest.mark.row("goals", 6)
def test_the_run_log_reports_reprocessed_and_copied(
        indexed: Workspace) -> None:
    """Goals 6: the run log of index holds both numbers."""
    indexed.write(LORA_MD, LORA_TEXT + "\nMultiple adapters share it.\n")
    done: Finished = indexed.index()
    assert done.returncode == 0, done.stderr
    logged: str = indexed.messages("index", "final")
    assert f"1 files reprocessed, {TOTAL - 1} copied" in logged


@pytest.mark.row("goals", 6)
def test_an_edit_of_the_same_length_is_detected(indexed: Workspace) -> None:
    """Spec point 4.1 case 11: the content hash decides, not the size."""
    indexed.write(LORA_MD, LORA_TEXT.replace("value is 1", "value is 4"))
    built: IndexOutput = _build()
    assert built.reprocessed == 1
    assert "value is 4" in "".join(
        chunk.text for chunk in _load().chunks[LORA_MD][1])


@pytest.mark.row("goals", 6)
def test_a_change_of_line_endings_is_detected(indexed: Workspace) -> None:
    """Spec point 4.1 cases 4 and 12: \\r\\n moves every position."""
    windows: str = SCHEDULER_TEXT.replace("\n", "\r\n")
    indexed.write(SCHEDULER_PY, windows)
    assert _build().reprocessed == 1
    for chunk in _load().chunks[SCHEDULER_PY][1]:
        cited = chunk.source
        assert chunk.text == windows[cited.first_character_index:
                                     cited.last_character_index]


@pytest.mark.row("goals", 6)
def test_a_new_date_without_a_change_builds_nothing(
        indexed: Workspace) -> None:
    """Spec point 4.1 case 16: a git checkout only touches the dates."""
    for path in MINI_FILES:
        os.utime(indexed.root / path, (1, 1))
    built: IndexOutput = _build()
    assert built.up_to_date
    assert built.version == "v1_2000"


@pytest.mark.row("goals", 6)
def test_a_deleted_file_is_dropped(indexed: Workspace) -> None:
    """Spec point 4.1 case 12: its chunks leave, nothing is reprocessed."""
    (indexed.root / LORA_MD).unlink()
    built: IndexOutput = _build()
    assert (built.reprocessed, built.copied) == (0, TOTAL - 1)
    assert LORA_MD not in _load().chunks


@pytest.mark.row("goals", 6)
def test_a_renamed_file_changes_its_path_in_the_index(
        indexed: Workspace) -> None:
    """Spec point 4.1 case 12: the old path never stays cited."""
    moved: str = f"{CORPUS}/docs/features/adapters.md"
    (indexed.root / LORA_MD).rename(indexed.root / moved)
    _build()
    chunks = _load().chunks
    assert LORA_MD not in chunks
    assert {one.source.file_path for one in chunks[moved][1]} == {moved}


@pytest.mark.row("goals", 6)
def test_a_file_that_becomes_empty_is_dropped(indexed: Workspace) -> None:
    """Spec point 4.1 cases 5 and 12: an emptied file has no chunk."""
    indexed.write(LORA_MD, "")
    _build()
    assert LORA_MD not in _load().chunks


@pytest.mark.row("goals", 6)
def test_a_file_that_becomes_invalid_utf8_is_dropped(
        indexed: Workspace) -> None:
    """Spec point 4.1 cases 4 and 12: skipped, never the old chunks."""
    (indexed.root / LORA_MD).write_bytes(b"# LoRA \xe9 adapter\n")
    built: IndexOutput = _build()
    assert built.skipped == {LORA_MD: "not UTF-8"}
    assert LORA_MD not in _load().chunks


@pytest.mark.row("goals", 6)
def test_a_new_chunk_size_reuses_nothing(indexed: Workspace) -> None:
    """Spec point 4.1 case 13: a 2000 chunk would break size 200."""
    built: IndexOutput = _build(200)
    assert (built.version, built.copied) == ("v1_200", 0)
    assert max(len(chunk.text) for _, chunks in _load().chunks.values()
               for chunk in chunks) <= 200


@pytest.mark.row("goals", 6)
def test_unchanged_files_keep_their_vectors(indexed: Workspace) -> None:
    """Goals 6: the vectors of the other files are copied as they are."""
    before = _load().vectors
    assert before is not None
    indexed.write(LORA_MD, LORA_TEXT + "\nMultiple adapters share it.\n")
    _build()
    indexed.wait_vectors()
    after = _load().vectors
    assert after is not None
    same: Dict[str, bool] = {
        name: np.array_equal(matrix, after[path][1][name])
        for path, (_, matrices) in before.items() if path != LORA_MD
        for name, matrix in matrices.items()}
    assert same and all(same.values())


@pytest.mark.row("goals", 6)
def test_the_lexical_data_follow_the_last_change(
        indexed: Workspace) -> None:
    """Spec point 4.1 case 12: BM25 is computed again over all chunks."""
    indexed.write(LORA_MD, LORA_TEXT + "\nSpeculators hotswap here.\n")
    assert "hotswap" not in _load().bm25.idf
    _build()
    assert "hotswap" in _load().bm25.idf


@pytest.mark.row("goals", 6)
def test_ten_changes_in_a_row_keep_one_version(indexed: Workspace) -> None:
    """Spec point 4.1 case 13: each new corpus deletes the old one."""
    for step in range(10):
        indexed.write(LORA_MD, LORA_TEXT + f"\nRevision {step}.\n")
        assert _build().reprocessed == 1
    indexed.stop_background()
    versions = [one.name for one in indexed.processed.glob("v*")]
    assert versions == ["v11_2000"]
