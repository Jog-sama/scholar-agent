import json
import requests
import xml.etree.ElementTree as ET
from duckduckgo_search import DDGS


def arxiv_search(query: str, max_results: int = 6) -> str:
    url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance"
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        root = ET.fromstring(resp.content)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        papers = []
        for entry in root.findall("a:entry", ns):
            arxiv_id = entry.find("a:id", ns).text.split("/abs/")[-1]
            title = entry.find("a:title", ns).text.strip().replace("\n", " ")
            abstract = entry.find("a:summary", ns).text.strip()[:500]
            published = entry.find("a:published", ns).text[:7]
            authors = [a.find("a:name", ns).text for a in entry.findall("a:author", ns)][:3]
            papers.append({
                "id": arxiv_id,
                "title": title,
                "authors": authors,
                "published": published,
                "abstract": abstract
            })
        return json.dumps(papers, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def semantic_scholar_search(query: str, max_results: int = 5) -> str:
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": max_results,
        "fields": "title,authors,year,citationCount,abstract,tldr"
    }
    try:
        resp = requests.get(
            url, params=params,
            headers={"User-Agent": "ScholarAgent/1.0"},
            timeout=15
        )
        data = resp.json()
        papers = []
        for p in data.get("data", []):
            papers.append({
                "title": p.get("title", ""),
                "authors": [a["name"] for a in p.get("authors", [])[:3]],
                "year": p.get("year"),
                "citations": p.get("citationCount", 0),
                "tldr": (p.get("tldr") or {}).get("text", ""),
                "abstract": (p.get("abstract") or "")[:500]
            })
        papers.sort(key=lambda x: -(x["citations"] or 0))
        return json.dumps(papers, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def web_search(query: str, max_results: int = 5) -> str:
    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", "")[:400]
                })
        return json.dumps(results, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


TOOL_FUNCTIONS = {
    "arxiv_search": arxiv_search,
    "semantic_scholar_search": semantic_scholar_search,
    "web_search": web_search
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "arxiv_search",
            "description": "Search ArXiv for recent preprints. Best for ML and AI papers. Returns title, abstract, authors, ArXiv ID, and publish date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords to search for"},
                    "max_results": {"type": "integer", "description": "Number of results to return", "default": 6}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_scholar_search",
            "description": "Search Semantic Scholar for academic papers with citation counts and TL;DR summaries sorted by influence. Best for finding foundational work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "Number of results to return", "default": 5}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the open web via DuckDuckGo. Useful for blog posts, GitHub repos, benchmarks, tutorials, and recent news not yet on ArXiv.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query"},
                    "max_results": {"type": "integer", "description": "Number of results to return", "default": 5}
                },
                "required": ["query"]
            }
        }
    }
]
