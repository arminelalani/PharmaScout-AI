import json
import time
import re
import html
import urllib.request
import urllib.parse
import urllib.error

from functools import lru_cache
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("Dataset Discovery")

ZENODO_API = "https://zenodo.org/api/records"


# Step 1: Send requests to Zenodo

def zenodo_request(params):

    url = ZENODO_API + "?" + urllib.parse.urlencode(params)

    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "PharmaScoutAI"
        }
    )

    for attempt in range(3):

        try:
            with urllib.request.urlopen(
                request,
                timeout=45
            ) as response:

                return json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.HTTPError as error:

            if error.code not in [
                429, 500, 502, 503, 504
            ] or attempt == 2:
                raise

            time.sleep(2 ** attempt)

        except (OSError, TimeoutError):

            if attempt == 2:
                raise

            time.sleep(2 ** attempt)


# Step 2: Clean HTML descriptions

def clean_description(text):

    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(text)

    return " ".join(text.split())


# Step 3: Retrieve dataset metadata

@lru_cache(maxsize=128)
def retrieve_datasets(query, limit=10):

    params = {
        "q": f"({query}) AND resource_type.type:dataset",
        "size": limit,
        "sort": "bestmatch"
    }

    response = zenodo_request(params)

    hits = response.get("hits", {})
    records = hits.get("hits", [])

    total = hits.get("total", 0)

    if isinstance(total, dict):
        total = total.get("value", 0)

    datasets = []

    for record in records:

        metadata = record.get("metadata", {})
        links = record.get("links", {})

        files = []

        for file in record.get("files", []) or []:

            files.append({
                "filename": file.get("key"),
                "size_bytes": file.get("size")
            })

        license_info = metadata.get("license")

        if isinstance(license_info, dict):
            license_info = license_info.get("id")

        datasets.append({
            "source": "Zenodo",
            "record_id": str(record.get("id", "")),
            "title": metadata.get("title", ""),
            "description": clean_description(
                metadata.get("description", "")
            ),
            "doi": record.get("doi") or metadata.get("doi"),
            "url": links.get("self_html") or (
                f"https://zenodo.org/records/{record['id']}"
            ),
            "publication_date": metadata.get(
                "publication_date"
            ),
            "access_right": metadata.get(
                "access_right", "unknown"
            ),
            "license": license_info,
            "keywords": metadata.get("keywords", []),
            "files": files
        })

    return {
        "source": "Zenodo",
        "query": query,
        "total_matches": total,
        "returned": len(datasets),
        "datasets": datasets
    }


# Step 4: Register MCP tool

@mcp.tool()
def search_datasets(
    query: str,
    limit: int = 10
) -> str:
    """
    Search Zenodo for published scientific datasets.

    Returns dataset titles, descriptions, DOI,
    access rights, licenses and available file metadata.

    Use concise scientific terms and synonyms.

    A search result does not guarantee that
    the dataset contains the required features
    or outcome labels.

    Zero results do not prove that no dataset exists.

    Maximum 20 records per search.
    """

    query = query.strip()

    if not query:
        raise ValueError("Empty query")

    if len(query) > 1000:
        raise ValueError("Query exceeds 1000 characters")

    limit = max(1, min(limit, 20))

    result = retrieve_datasets(query, limit)

    return json.dumps(
        result,
        ensure_ascii=False
    )


# Step 5: Start MCP server

if __name__ == "__main__":
    mcp.run(transport="stdio")