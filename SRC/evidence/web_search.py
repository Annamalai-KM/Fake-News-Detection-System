import requests
from datetime import datetime, timedelta

GDELT_EVENTS_API = "https://api.gdeltproject.org/api/v2/events/search"

def query_gdelt(query, days=7):
    """
    Query GDELT for recent global events related to the news text
    """
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=days)

    params = {
        "query": query,
        "mode": "ArtList",
        "maxrecords": 10,
        "format": "json",
        "startdatetime": start_date.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end_date.strftime("%Y%m%d%H%M%S"),
    }

    try:
        response = requests.get(GDELT_EVENTS_API, params=params, timeout=10)
        if response.status_code != 200:
            return {"status": "NO_EVIDENCE"}

        data = response.json()
        articles = data.get("articles", [])

        if not articles:
            return {"status": "NO_EVIDENCE"}

        sources = set()
        urls = []

        for a in articles:
            if "source" in a:
                sources.add(a["source"])
            if "url" in a:
                urls.append(a["url"])

        evidence_score = min(len(sources) / 5, 1.0)

        return {
            "status": "EVIDENCE_FOUND",
            "sources": list(sources),
            "urls": urls[:5],
            "score": round(evidence_score, 2)
        }

    except Exception:
        return {"status": "NO_EVIDENCE"}