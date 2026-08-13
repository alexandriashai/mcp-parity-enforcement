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


@mcp.resource("docs://about")
async def about() -> str:
    """About this MCP server and its data sources."""
    return (
        "Parity Enforcement Search MCP Server\n\n"
        "Search mental health parity (MHPAEA) enforcement documents. The only "
        "searchable parity enforcement database available.\n\n"
        "Data Sources:\n"
        "- DOL/EBSA Reports to Congress on MHPAEA enforcement\n"
        "- CMS enforcement letters and actions\n"
        "- State-level parity enforcement actions\n"
        "- ParityTrack state parity law profiles and enforcement data\n\n"
        "Powered by Qdrant vector search for semantic document matching.\n\n"
        "Use Cases:\n"
        "- Find parity violation precedent for MHPAEA compliance arguments\n"
        "- Identify NQTL (non-quantitative treatment limitation) violations\n"
        "- Document insurer patterns of behavioral health discrimination\n"
        "- Research state-level parity enforcement actions\n\n"
        "Tools:\n"
        "- search_parity_enforcement: Semantic search over enforcement documents\n"
        "- index_enforcement_data: Scrape and index enforcement documents\n"
        "- parity_database_status: Check database indexing status\n"
    )


@mcp.prompt()
async def nqtl_violation_research(nqtl_type: str = "prior authorization", condition: str = "substance use disorder") -> str:
    """Research NQTL parity violations for a specific treatment limitation type."""
    return (
        f"Research parity violations related to {nqtl_type} for {condition}.\n\n"
        f"1. Search enforcement documents: search_parity_enforcement "
        f"query='NQTL {nqtl_type} {condition} parity violation'\n"
        f"2. Search for federal enforcement: search_parity_enforcement "
        f"query='{nqtl_type} behavioral health discrimination' doc_type='federal_enforcement'\n"
        f"3. Search for state actions: search_parity_enforcement "
        f"query='{nqtl_type} {condition}' doc_type='state_enforcement'\n\n"
        f"Identify enforcement precedent showing that applying {nqtl_type} more "
        f"stringently to {condition} than to medical/surgical conditions violates MHPAEA."
    )


@mcp.prompt()
async def state_parity_profile(state: str = "CALIFORNIA") -> str:
    """Get a state's mental health parity enforcement profile."""
    return (
        f"Research mental health parity enforcement in {state}.\n\n"
        f"1. Search for state profile: search_parity_enforcement "
        f"query='parity law enforcement' state='{state}' doc_type='state_profile'\n"
        f"2. Search for state enforcement actions: search_parity_enforcement "
        f"query='enforcement action violation' state='{state}' doc_type='state_enforcement'\n\n"
        f"Summarize {state}'s parity laws, enforcement history, and any notable actions."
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
