"""Local MCP server exposing PubMed search over stdio."""
import os, json, time, urllib.request, urllib.parse, xml.etree.ElementTree as ET
from functools import lru_cache
from mcp.server.fastmcp import FastMCP
mcp = FastMCP('PubMed')
import urllib.error
def ncbi(endpoint, params):
    params = dict(params, tool="PharmaScoutAI")

    for env, key in [
        ("NCBI_EMAIL", "email"),
        ("NCBI_API_KEY", "api_key")
    ]:
        if os.getenv(env):
            params[key] = os.environ[env]

    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        + endpoint
        + "?"
        + urllib.parse.urlencode(params)
    )

    for attempt in range(4):
        time.sleep(0.4)

        try:
            with urllib.request.urlopen(
                url, timeout=45
            ) as response:
                return response.read()

        except urllib.error.HTTPError as error:
            if error.code not in (
                429, 500, 502, 503, 504
            ):
                raise

            if attempt == 3:
                raise

            time.sleep(2 ** attempt)

        except (OSError, TimeoutError):
            if attempt == 3:
                raise

            time.sleep(2 ** attempt)

@lru_cache(maxsize=128)
def retrieve(query, limit):

    # Step 1: Search PubMed
    search_response = json.loads(
        ncbi(
            "esearch.fcgi",
            {
                "db": "pubmed",
                "term": query,
                "retmax": limit,
                "retmode": "json",
                "sort": "relevance"
            }
        )
    )

    search_result = search_response["esearchresult"]

    ids = search_result.get("idlist", [])
    total_matches = int(search_result.get("count", 0))

    query_translation = search_result.get(
        "querytranslation", query
    )

    if not ids:
        return []

    # Step 2: Retrieve article records
    root = ET.fromstring(
        ncbi(
            "efetch.fcgi",
            {
                "db": "pubmed",
                "id": ",".join(ids),
                "retmode": "xml"
            }
        )
    )

    papers = {}

    # Step 3: Extract article information
    for article in root.findall(".//PubmedArticle"):

        pmid = article.findtext("./MedlineCitation/PMID")

        title_element = article.find(
            "./MedlineCitation/Article/ArticleTitle"
        )

        title = (
            "".join(title_element.itertext())
            if title_element is not None
            else ""
        )

        sections = []

        for section in article.findall(
            "./MedlineCitation/Article/Abstract/AbstractText"
        ):
            label = section.get("Label", "")
            content = "".join(section.itertext())

            sections.append(
                f"{label}: {content}" if label else content
            )

        abstract = "\n".join(sections)

        year = (
            article.findtext(".//JournalIssue/PubDate/Year")
            or article.findtext(
                ".//JournalIssue/PubDate/MedlineDate"
            )
            or "Unknown"
        )

        publication_types = [
            "".join(p.itertext())
            for p in article.findall(
                ".//PublicationTypeList/PublicationType"
            )
        ]

        if pmid and abstract.strip():

            papers[pmid] = {
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "year": year,
                "publication_types": publication_types,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "search_metadata": {
                    "query": query,
                    "total_matches": total_matches,
                    "query_translation": query_translation
                }
            }

    return [
        papers[pmid]
        for pmid in ids
        if pmid in papers
    ]

@mcp.tool()
def search_pubmed(
    query: str,
    limit: int = 10
) -> str:
    """
    Search PubMed for scientific literature.

    Use concise Boolean queries with relevant
    scientific terms and synonyms.

    Returns article titles, abstracts, PMIDs,
    publication types and search metadata.

    If few results are found, try broader queries
    by removing unnecessary restrictions.

    Maximum 20 articles per search.
    """

    query = query.strip()

    if not query:
        raise ValueError("Empty query")

    if len(query) > 1000:
        raise ValueError("Query exceeds 1000 characters")

    limit = max(1, min(limit, 20))

    papers = retrieve(query, limit)

    return json.dumps(
        papers,
        ensure_ascii=False
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")