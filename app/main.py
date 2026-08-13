"""Parity Enforcement MCP Server — FastAPI application."""
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from .services import parity_search, scraper

app = FastAPI(title="Parity Enforcement MCP Server", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
async def _warm_embedder() -> None:
    """
    Load the embedding model at boot rather than on the first query.

    Two reasons, and the second is why it is here rather than left lazy.

    Latency: the model takes about seven seconds to load, and lazily that cost
    lands on whichever user asks the first question after a restart.

    Honesty: /health reports embedding_state, and lazily that state reads
    "not-loaded" on a fresh boot — so a healthy server announced itself as
    degraded until someone happened to search. A health check that is wrong
    immediately after a restart is wrong exactly when it is being read.
    """
    parity_search.get_model()


@app.get("/health")
async def health():
    stats = parity_search.get_collection_stats()
    # "ok" used to mean only that Qdrant answered, while the thing producing
    # the vectors was a placeholder returning noise. Health that reports the
    # socket rather than the capability is how a search server sits broken for
    # months looking fine, so "ok" now requires a real embedder.
    semantic = stats.get("embeddings_semantic", False)
    return {
        "status": "ok" if semantic else "degraded",
        "source": "qdrant_semantic_search",
        "documents": stats["points_count"],
        "embedding_model": stats.get("embedding_model"),
        "embedding_state": stats.get("embedding_state"),
        "semantic_search": semantic,
        **({} if semantic else {
            "warning": "Embeddings are the non-semantic fallback. Ranking is "
                       "keyword-ish at best; do not present scores as relevance.",
        }),
    }

@app.get("/")
def root():
    return {"name": "Parity Enforcement MCP Server", "version": "1.0.0", "docs": "/docs", "mcp": "https://parity.wyldfyre.ai/mcp"}

@app.get("/search")
async def search(q: str = Query(...), doc_type: str = Query(""), state: str = Query(""), limit: int = Query(10)):
    return parity_search.search_documents(q, doc_type, state, limit)

@app.post("/index")
async def index_data():
    return await scraper.run_full_scrape()
