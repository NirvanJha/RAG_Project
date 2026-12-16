import uuid

from app.ingestion.ids import chunk_point_id, content_hash


def test_point_id_is_deterministic_and_valid_uuid():
    a = chunk_point_id("true", "cronjobs.docx", 3)
    assert a == chunk_point_id("true", "cronjobs.docx", 3)
    uuid.UUID(a)


def test_point_id_differs_by_source_type_file_and_index():
    ids = {
        chunk_point_id("true", "a.pdf", 0),
        chunk_point_id("true", "a.pdf", 1),
        chunk_point_id("true", "b.pdf", 0),
        chunk_point_id("noisy", "a.pdf", 0),
    }
    assert len(ids) == 4


def test_content_hash_stable():
    assert content_hash("hello") == content_hash("hello")
    assert content_hash("hello") != content_hash("hello!")
