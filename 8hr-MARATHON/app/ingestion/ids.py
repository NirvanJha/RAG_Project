"""Deterministic identifiers for indexed chunks."""
import hashlib
import uuid

# Fixed namespace so the same (source, chunk_index) always maps to the same point ID.
_NAMESPACE = uuid.UUID("6f1c1a3e-6c0b-4f43-9d5e-2a7a3c1b9e10")


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_point_id(source_type: str, source: str, chunk_index: int) -> str:
    """
    Stable Qdrant point ID. Re-ingesting a file overwrites its points instead
    of duplicating them (random uuid4 IDs made every re-run add a full copy).
    """
    return str(uuid.uuid5(_NAMESPACE, f"{source_type}/{source}#{chunk_index}"))
