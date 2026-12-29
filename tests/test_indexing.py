"""Indexing accepts every document type that the README promises."""

import json

import pytest

from app.ingestion.indexer import DocumentIndexer
from scripts import init_metadata_db


class RecordingStore:
    """Rejects a chunk without a source row, like the PostgreSQL foreign key."""

    def __init__(self):
        self.sources = {}
        self.chunks = []

    def upsert_source_document(self, source):
        self.sources[source["source_path"]] = source

    def upsert_chunk_metadata(self, chunk):
        assert chunk["source"] in self.sources
        self.chunks.append(chunk)


@pytest.fixture
def index(tmp_path, monkeypatch):
    def run(name: str, content: bytes) -> RecordingStore:
        path = tmp_path / "data" / "raw" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(init_metadata_db, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(init_metadata_db, "SOURCE_DIR", tmp_path / "data" / "raw")
        monkeypatch.setattr(
            init_metadata_db, "CHUNKS_PATH", tmp_path / "data" / "processed" / "chunks.jsonl"
        )

        DocumentIndexer().index_documents("data/raw")
        store = RecordingStore()
        init_metadata_db.sync_sources(store)
        init_metadata_db.sync_chunks(store)
        return store

    return run


@pytest.mark.parametrize(
    "name",
    ["notes.txt", "notes.md", "NOTES.TXT", "official_sources/fees.md", "a/b/deep.txt"],
)
def test_supported_files_are_indexed_anywhere_under_raw(index, name):
    store = index(name, b"The fee is 41 yuan.")
    assert [chunk["source"] for chunk in store.chunks] == [f"data/raw/{name}"]


def test_windows_1251_text_is_decoded(index):
    store = index("fees.md", "Сбор 41 юань".encode("cp1251"))
    assert len(store.chunks) == 1


def test_unicode_line_separator_does_not_break_metadata(index):
    store = index("fees.md", "Opening hours\u2028are 10:00 to 12:00".encode())
    assert len(store.chunks) == 1


def test_frontmatter_is_read_from_a_file_with_bom(index):
    text = '\ufeff---\ntitle: "Fees"\nofficial_source: false\n---\nThe fee is 41 yuan.'
    source = index("fees.md", text.encode()).sources["data/raw/fees.md"]
    assert source["title"] == "Fees"
    assert source["official_source"] is False


def test_chunks_file_keeps_non_ascii_text(index, tmp_path):
    index("fees.md", "Сбор 41 юань".encode())
    line = (tmp_path / "data" / "processed" / "chunks.jsonl").read_text(encoding="utf-8")
    assert json.loads(line)["text"] == "Сбор 41 юань"
