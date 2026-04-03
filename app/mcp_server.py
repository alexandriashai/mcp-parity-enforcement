"""MCP Server for MHPAEA Parity Enforcement — semantic search over enforcement documents."""

from dotenv import load_dotenv
load_dotenv()

from mcp.server.fastmcp import FastMCP
from .services import parity_search, scraper

mcp = FastMCP(
    "Parity Enforcement",
    instructions="Search mental health parity (MHPAEA) enforcement documents — DOL reports, "
                 "CMS enforcement letters, state enforcement actions, and ParityTrack data. "
                 "The only searchable parity enforcement database. Use for MHPAEA compliance "
                 "arguments and demonstrating insurer parity violations.",
    host="0.0.0.0",
    port=8161,
)


@mcp.tool()
async def search_parity_enforcement(
    query: str,
    doc_type: str = "",
    state: str = "",
    limit: int = 10,
) -> str:
    """Semantic search over mental health parity enforcement documents.
    This is the only searchable database of MHPAEA enforcement actions.

    Args:
        query: Search terms (e.g., "NQTL prior authorization behavioral health", "residential treatment denial")
        doc_type: Filter — "dol_report", "federal_enforcement", "state_enforcement", "state_profile", or "" for all
        state: State name filter (e.g., "CALIFORNIA") or "" for all
        limit: Max results (default 10)
    """
    results = parity_search.search_documents(query, doc_type, state, min(limit, 20))

    if not results:
        return f"No parity enforcement documents found for: {query}. The database may need indexing — try the index_enforcement_data tool first."

    lines = [f"**Parity enforcement search:** {query}\n"]
    for r in results:
        score = f" (relevance: {r['score']:.2f})" if r.get("score") else ""
        lines.append(f"### {r.get('title', 'Untitled')}{score}")
        meta = []
        if r.get("source"):
            meta.append(f"Source: {r['source']}")
        if r.get("state"):
            meta.append(f"State: {r['state']}")
        if r.get("date"):
            meta.append(f"Date: {r['date']}")
        if r.get("insurer"):
            meta.append(f"Insurer: {r['insurer']}")
        if meta:
            lines.append(f"**{' | '.join(meta)}**")
        if r.get("url"):
            lines.append(f"[Source]({r['url']})")
        if r.get("text"):
            lines.append(f"\n{r['text']}")
        lines.append("")

    return "\n".join(lines)


@mcp.tool()
async def index_enforcement_data() -> str:
    """Scrape and index parity enforcement documents from DOL, CMS, and ParityTrack.
    Run this to populate or refresh the enforcement database.
    """
    results = await scraper.run_full_scrape()
    stats = parity_search.get_collection_stats()

    lines = [
        "## Parity Enforcement Index Updated",
        "",
        f"**Documents indexed this run:**",
        f"- ParityTrack enforcement actions: {results['paritytrack_enforcement']}",
        f"- ParityTrack state profiles: {results['paritytrack_states']}",
        f"- DOL/EBSA pages: {results['dol']}",
        "",
        f"**Total in database:** {stats['points_count']} documents",
    ]

    return "\n".join(lines)


@mcp.tool()
async def parity_database_status() -> str:
    """Check the status of the parity enforcement database."""
    stats = parity_search.get_collection_stats()
    return (
        f"**Parity Enforcement Database**\n"
        f"Documents indexed: {stats['points_count']}\n"
        f"Status: {stats['status']}\n\n"
        f"If the database is empty, run `index_enforcement_data` to populate it."
    )
