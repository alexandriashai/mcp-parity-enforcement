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


MODEL_NAME = os.getenv("PARITY_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_model = None
_model_state = "not-loaded"


def get_model():
    """Load the sentence-transformer once. Records why, if it cannot."""
    global _model, _model_state
    if _model is None and _model_state in ("not-loaded",):
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(MODEL_NAME)
            dim = _model.get_sentence_embedding_dimension()
            if dim != VECTOR_DIM:
                _model = None
                _model_state = f"dim-mismatch: model {dim} vs collection {VECTOR_DIM}"
            else:
                _model_state = "ok"
        except Exception as exc:  # noqa: BLE001 - the reason matters more than the type
            _model = None
            _model_state = f"load-failed: {type(exc).__name__}: {exc}"[:200]
    return _model


def embed(text: str) -> list[float]:
    """
    Embed text for indexing or querying.

    THIS FUNCTION USED TO BE THE FALLBACK, AND ONLY THE FALLBACK.
    `_simple_embed` was called unconditionally at both call sites while its own
    docstring described it as what to use "when no model is available". No code
    ever tried to load a model, and sentence-transformers was not installed, so
    the placeholder was the whole implementation and nothing said so.

    Two things were wrong with it, and the second is worse than the first.

    1. Character-trigram hashing is not semantic. Measured before this change:
       an on-topic query scored 0.206 and "how do I bake sourdough bread"
       scored 0.205 against the same corpus.

    2. It used Python's builtin hash() on strings, which is SEED-RANDOMISED PER
       PROCESS. The same sentence embedded in two interpreters produced two
       unrelated vectors — verified by running the identical function twice and
       diffing the output. So documents indexed by one process were being
       searched with vectors from another, and every stored vector became noise
       the moment the service restarted. The scores were not weak similarity,
       they were arbitrary, and nothing in the output distinguished the two.

    The fallback below is kept, because a search server that returns an error is
    worse than one that degrades. But it is now deterministic (md5, stable
    across processes) and, more importantly, LOUD: _model_state carries the
    reason and parity_database_status reports it, so a degraded server says so
    instead of quietly returning nonsense with confident-looking scores.
    """
    model = get_model()
    if model is not None:
        return model.encode(text, normalize_embeddings=True).tolist()

    import math
    vec = [0.0] * VECTOR_DIM
    lowered = text.lower()
    for i in range(len(lowered) - 2):
        trigram = lowered[i:i + 3].encode("utf-8", "ignore")
        # md5, NOT hash(): stable across processes, which the builtin is not.
        idx = int.from_bytes(hashlib.md5(trigram).digest()[:4], "big") % VECTOR_DIM
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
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
    vector = embed(text)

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
    vector = embed(query)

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
            # A degraded embedder must be visible from the outside. When this
            # says anything but "ok", scores are trigram noise and callers
            # should treat ranking as unreliable rather than merely weak.
            "embedding_model": MODEL_NAME,
            "embedding_state": _model_state,
            "embeddings_semantic": _model_state == "ok",
        }
    except Exception:
        return {"collection": COLLECTION, "points_count": 0, "status": "not_created"}
