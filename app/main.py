"""Parity Enforcement MCP Server — FastAPI application."""
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from .services import parity_search, scraper

app = FastAPI(title="Parity Enforcement MCP Server", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
async def health():
    stats = parity_search.get_collection_stats()
    return {"status": "ok", "source": "qdrant_semantic_search", "documents": stats["points_count"]}

@app.get("/")
def root():
    return {"name": "Parity Enforcement MCP Server", "version": "1.0.0", "docs": "/docs", "mcp": "https://parity.wyldfyre.ai/mcp"}

@app.get("/search")
async def search(q: str = Query(...), doc_type: str = Query(""), state: str = Query(""), limit: int = Query(10)):
    return parity_search.search_documents(q, doc_type, state, limit)

@app.post("/index")
async def index_data():
    return await scraper.run_full_scrape()
