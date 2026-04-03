"""MHPAEA enforcement search — semantic search over Qdrant-indexed enforcement documents."""

import os
import hashlib
import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

COLLECTION = "parity_enforcement"
VECTOR_DIM = 384  # all-MiniLM-L6-v2 dimension

_qdrant: QdrantClient | None = None
_http = httpx.AsyncClient(timeout=15.0)


def get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(
            host=QDRANT_HOST, port=QDRANT_PORT,
            api_key=QDRANT_API_KEY if QDRANT_API_KEY else None,
            https=False,
        )
        # Ensure collection exists
        collections = [c.name for c in _qdrant.get_collections().collections]
        if COLLECTION not in collections:
            _qdrant.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )
    return _qdrant


def _text_to_id(text: str) -> str:
    return hashlib.md5(text[:200].encode()).hexdigest()


def _simple_embed(text: str) -> list[float]:
    """Simple bag-of-words embedding as fallback when no model is available.
    Uses character trigram hashing into a fixed-size vector."""
    import math
    vec = [0.0] * VECTOR_DIM
    text_lower = text.lower()
    for i in range(len(text_lower) - 2):
        trigram = text_lower[i:i+3]
        idx = hash(trigram) % VECTOR_DIM
        vec[idx] += 1.0
    # Normalize
    norm = math.sqrt(sum(v*v for v in vec)) or 1.0
    return [v / norm for v in vec]


def index_document(
    text: str,
    source: str,
    doc_type: str,
    title: str = "",
    url: str = "",
    date: str = "",
    state: str = "",
    insurer: str = "",
) -> str:
    """Index a parity enforcement document into Qdrant."""
    client = get_qdrant()
    doc_id = _text_to_id(text)
    vector = _simple_embed(text)

    client.upsert(
        collection_name=COLLECTION,
        points=[PointStruct(
            id=doc_id,
            vector=vector,
            payload={
                "text": text[:5000],
                "source": source,
                "doc_type": doc_type,
                "title": title,
                "url": url,
                "date": date,
                "state": state,
                "insurer": insurer,
            },
        )],
    )
    return doc_id


def search_documents(
    query: str,
    doc_type: str = "",
    state: str = "",
    limit: int = 10,
) -> list[dict]:
    """Semantic search over indexed parity enforcement documents."""
    client = get_qdrant()
    vector = _simple_embed(query)

    filter_conditions = []
    if doc_type:
        filter_conditions.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
    if state:
        filter_conditions.append(FieldCondition(key="state", match=MatchValue(value=state.upper())))

    query_filter = Filter(must=filter_conditions) if filter_conditions else None

    results = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        query_filter=query_filter,
        limit=min(limit, 20),
        with_payload=True,
    )

    return [
        {
            "score": r.score,
            "title": r.payload.get("title", ""),
            "source": r.payload.get("source", ""),
            "doc_type": r.payload.get("doc_type", ""),
            "date": r.payload.get("date", ""),
            "state": r.payload.get("state", ""),
            "insurer": r.payload.get("insurer", ""),
            "url": r.payload.get("url", ""),
            "text": r.payload.get("text", "")[:500],
        }
        for r in results.points
    ]


def get_collection_stats() -> dict:
    """Get stats on indexed documents."""
    client = get_qdrant()
    try:
        info = client.get_collection(COLLECTION)
        return {
            "collection": COLLECTION,
            "points_count": info.points_count,
            "status": info.status.value if info.status else "unknown",
        }
    except Exception:
        return {"collection": COLLECTION, "points_count": 0, "status": "not_created"}
