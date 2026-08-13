"""Scrape and index parity enforcement documents from DOL, CMS, and ParityTrack."""

import asyncio

import httpx
from bs4 import BeautifulSoup
from .parity_search import index_document

_http = httpx.AsyncClient(timeout=30.0, follow_redirects=True)

# Known DOL MHPAEA Reports to Congress
DOL_REPORTS = [
    {
        "title": "2024 MHPAEA Report to Congress",
        "url": "https://www.dol.gov/sites/dolgov/files/ebsa/laws-and-regulations/laws/mental-health-parity/report-to-congress-2024.pdf",
        "date": "2024",
        "doc_type": "dol_report",
    },
    {
        "title": "2023 MHPAEA Report to Congress",
        "url": "https://www.dol.gov/sites/dolgov/files/ebsa/laws-and-regulations/laws/mental-health-parity/report-to-congress-2023.pdf",
        "date": "2023",
        "doc_type": "dol_report",
    },
]

# ParityTrack state enforcement pages
PARITYTRACK_STATES = [
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
    "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
    "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana",
    "maine", "maryland", "massachusetts", "michigan", "minnesota",
    "mississippi", "missouri", "montana", "nebraska", "nevada",
    "new-hampshire", "new-jersey", "new-mexico", "new-york",
    "north-carolina", "north-dakota", "ohio", "oklahoma", "oregon",
    "pennsylvania", "rhode-island", "south-carolina", "south-dakota",
    "tennessee", "texas", "utah", "vermont", "virginia", "washington",
    "west-virginia", "wisconsin", "wyoming",
]


async def scrape_paritytrack_enforcement() -> int:
    """Scrape ParityTrack state enforcement actions page."""
    count = 0
    url = "https://www.paritytrack.org/resources/state-parity-enforcement-actions/"

    try:
        resp = await _http.get(url)
        if resp.status_code != 200:
            return 0
        soup = BeautifulSoup(resp.text, "html.parser")

        # Extract text blocks — enforcement actions are in the main content
        content = soup.find("main") or soup.find("article") or soup.find("div", class_="entry-content")
        if not content:
            # Fall back to body text
            content = soup.body

        if content:
            text = content.get_text(separator="\n", strip=True)
            # Split into sections by state headers or paragraph breaks
            sections = text.split("\n\n")
            for section in sections:
                section = section.strip()
                if len(section) > 100:  # Skip tiny fragments
                    index_document(
                        text=section,
                        source="ParityTrack",
                        doc_type="state_enforcement",
                        title="State Parity Enforcement Action",
                        url=url,
                    )
                    count += 1
    except Exception as e:
        print(f"Error scraping ParityTrack: {e}")

    return count


async def scrape_paritytrack_state(state: str) -> int:
    """Scrape a specific state's parity page from ParityTrack."""
    count = 0
    url = f"https://www.paritytrack.org/reports/{state}/"

    try:
        resp = await _http.get(url)
        if resp.status_code != 200:
            return 0
        soup = BeautifulSoup(resp.text, "html.parser")

        content = soup.find("main") or soup.find("article") or soup.body
        if content:
            text = content.get_text(separator="\n", strip=True)
            if len(text) > 200:
                state_abbr = state.upper().replace("-", " ")
                index_document(
                    text=text[:5000],
                    source="ParityTrack",
                    doc_type="state_profile",
                    title=f"Parity Profile: {state_abbr}",
                    url=url,
                    state=state_abbr,
                )
                count += 1
    except Exception as e:
        print(f"Error scraping ParityTrack {state}: {e}")

    return count


async def scrape_dol_parity_page() -> int:
    """Scrape the DOL MHPAEA main page for enforcement information."""
    count = 0
    url = "https://www.dol.gov/agencies/ebsa/laws-and-regulations/laws/mental-health-and-substance-use-disorder-parity"

    try:
        resp = await _http.get(url)
        if resp.status_code != 200:
            return 0
        soup = BeautifulSoup(resp.text, "html.parser")

        content = soup.find("main") or soup.body
        if content:
            text = content.get_text(separator="\n", strip=True)
            sections = text.split("\n\n")
            for section in sections:
                section = section.strip()
                if len(section) > 150:
                    index_document(
                        text=section,
                        source="DOL/EBSA",
                        doc_type="federal_enforcement",
                        title="DOL MHPAEA Enforcement",
                        url=url,
                    )
                    count += 1
    except Exception as e:
        print(f"Error scraping DOL: {e}")

    return count


async def run_full_scrape() -> dict:
    """Run the full scraping pipeline."""
    results = {"paritytrack_enforcement": 0, "paritytrack_states": 0, "dol": 0}

    results["paritytrack_enforcement"] = await scrape_paritytrack_enforcement()
    results["dol"] = await scrape_dol_parity_page()

    # ALL fifty states, not a hand-picked ten.
    #
    # This used to iterate a hardcoded "priority_states" list of ten while
    # PARITYTRACK_STATES right above it held all fifty. The result was a corpus
    # of twelve documents — those ten profiles, the DOL page, and one
    # enforcement action — behind a server that describes itself as "the only
    # searchable parity enforcement database".
    #
    # Twelve breaks the premise of semantic search. A top-3-of-12 query returns
    # a quarter of everything held, so the results look responsive to the
    # question while being close to a fixed list. Someone in Idaho or Alabama
    # got a confidently ranked answer assembled entirely from other states,
    # with nothing in the response saying their own was never indexed.
    failed: list[str] = []
    for state in PARITYTRACK_STATES:
        try:
            count = await scrape_paritytrack_state(state)
            results["paritytrack_states"] += count
        except Exception as exc:  # noqa: BLE001
            # One unreachable state must not abandon the other forty-nine, but
            # it must not vanish either: a silent skip is how a corpus quietly
            # shrinks back toward the old dozen with nobody noticing.
            failed.append(f"{state}: {type(exc).__name__}")
        # Deliberate pacing. Fifty sequential fetches at full tilt against a
        # small non-profit's site is rude, and rudeness gets this box blocked.
        await asyncio.sleep(0.5)

    results["states_attempted"] = len(PARITYTRACK_STATES)
    results["states_failed"] = failed

    return results
