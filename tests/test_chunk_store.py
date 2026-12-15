from backend.app import index
from backend.chunk_store import ChunkStore


def test_chunk_store_is_idempotent_and_preserves_metadata(tmp_path):
    store = ChunkStore(tmp_path)
    chunk = index.chunks[0]

    first = store.persist([chunk])
    second = store.persist([chunk])

    assert first == {"received": 1, "inserted": 1, "skipped": 0}
    assert second == {"received": 1, "inserted": 0, "skipped": 1}
    assert store.stats()["chunks"] == 1
    sample = store.samples(1)[0]
    assert sample["textbook_id"] == chunk["textbook_id"]
    assert sample["chapter_name"] == chunk["chapter"]
    assert sample["pdf_page_number"] == chunk["pdf_page_number"]
    assert sample["content_hash"]
