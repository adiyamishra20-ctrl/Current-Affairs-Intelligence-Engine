import hashlib
import time
from datetime import datetime, timezone
from typing import Iterable

import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup


def _clean_html(text: str) -> str:
    return BeautifulSoup(text or "", "html.parser").get_text(" ", strip=True)


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def fetch_rss(url: str, timeout: int = 15) -> list[dict]:
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "CurrentAffairsIntelligenceEngine/1.0"})
    response.raise_for_status()
    feed = feedparser.parse(response.content)
    rows = []
    for entry in feed.entries:
        title = _clean_html(entry.get("title", ""))
        summary = _clean_html(entry.get("summary", ""))
        rows.append({
            "id": _hash(f"{title}|{entry.get('link','')}"),
            "title": title,
            "summary": summary,
            "content": summary,
            "source": feed.feed.get("title", "RSS Feed"),
            "url": entry.get("link", ""),
            "published": entry.get("published", ""),
        })
    return rows


def fetch_feeds(feeds: Iterable[str], max_articles: int = 500, delay: float = 0.2) -> pd.DataFrame:
    all_rows = []
    for feed_url in feeds:
        try:
            all_rows.extend(fetch_rss(feed_url))
        except Exception as exc:
            print(f"[WARN] Could not fetch {feed_url}: {exc}")
        time.sleep(delay)
    df = pd.DataFrame(all_rows)
    if df.empty:
        return pd.DataFrame(columns=["id", "title", "summary", "content", "source", "url", "published"])
    return df.drop_duplicates(subset=["url", "title"]).head(max_articles).reset_index(drop=True)


def scrape_article(url: str, timeout: int = 15) -> dict:
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "CurrentAffairsIntelligenceEngine/1.0"})
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    content = " ".join(p for p in paragraphs if p)
    return {
        "id": _hash(url),
        "title": title,
        "summary": content[:500],
        "content": content,
        "source": url.split("/")[2],
        "url": url,
        "published": datetime.now(timezone.utc).isoformat(),
    }


def load_articles(path) -> pd.DataFrame:
    return pd.read_csv(path).fillna("")
