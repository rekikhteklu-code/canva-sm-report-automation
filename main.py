#!/usr/bin/env python3
"""
Analyze replies/comments for a given X (Twitter) post URL using the official X API v2.

Outputs:
- replies.csv: raw replies
- analysis.json: summary + clustering + stance buckets

Usage:
  export X_BEARER_TOKEN="YOUR_TOKEN"
  python main.py --url "https://x.com/AbiyAhmedAli/status/2023772172234203154" --max 500 --out out_dir

Notes:
- This script uses X API v2 Recent Search. If the conversation is older than the "recent" window,
  you may need Academic/Enterprise access or a different endpoint.
- No scraping is used.
"""

import os
import re
import json
import time
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests

try:
    import pandas as pd
except ImportError:
    pd = None  # optional

# Optional clustering dependencies
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
except ImportError:
    TfidfVectorizer = None
    KMeans = None


X_API_BASE = "https://api.x.com/2"  # X API v2 base


# -------------------------
# Helpers
# -------------------------

def extract_x_tweet_id(url: str) -> str:
    """
    Extract tweet ID from typical X/Twitter URL formats.
    Examples:
      https://x.com/user/status/1234567890
      https://twitter.com/user/status/1234567890
    """
    m = re.search(r"/status/(\d+)", url)
    if not m:
        raise ValueError("Could not extract tweet ID from URL. Expected .../status/<id>.")
    return m.group(1)


def x_headers() -> Dict[str, str]:
    token = os.getenv("X_BEARER_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing X_BEARER_TOKEN environment variable.")
    return {"Authorization": f"Bearer {token}"}


def safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def backoff_sleep(attempt: int) -> None:
    # Simple exponential backoff: 1,2,4,8,16...
    time.sleep(min(2 ** attempt, 30))


# -------------------------
# X API calls
# -------------------------

def get_tweet(tweet_id: str) -> Dict:
    url = f"{X_API_BASE}/tweets/{tweet_id}"
    params = {
        "tweet.fields": "created_at,public_metrics,author_id,lang",
        "expansions": "author_id",
        "user.fields": "username,name,verified"
    }
    r = requests.get(url, headers=x_headers(), params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def search_replies_by_conversation_id(conversation_id: str, max_total: int = 500) -> List[Dict]:
    """
    Fetch replies using recent search:
      query=conversation_id:<tweet_id> -is:retweet
    Paginates using next_token.

    Returns list of tweet objects (replies).
    """
    results: List[Dict] = []
    next_token: Optional[str] = None
    attempts = 0

    while len(results) < max_total:
        params = {
            "query": f"conversation_id:{conversation_id} -is:retweet",
            "max_results": 100,  # max allowed
            "tweet.fields": "created_at,public_metrics,author_id,lang,conversation_id,in_reply_to_user_id",
            "expansions": "author_id",
            "user.fields": "username,name,verified",
        }
        if next_token:
            params["next_token"] = next_token

        url = f"{X_API_BASE}/tweets/search/recent"
        r = requests.get(url, headers=x_headers(), params=params, timeout=30)

        # Handle rate limit / transient errors
        if r.status_code in (429, 500, 502, 503, 504):
            attempts += 1
            if attempts > 8:
                r.raise_for_status()
            backoff_sleep(attempts)
            continue

        r.raise_for_status()
        data = r.json()

        batch = data.get("data", [])
        results.extend(batch)

        meta = data.get("meta", {})
        next_token = meta.get("next_token")
        if not next_token or not batch:
            break

    return results[:max_total]


# -------------------------
# Analysis
# -------------------------

@dataclass
class StanceRule:
    label: str
    keywords: Tuple[str, ...]


STANCE_RULES = [
    StanceRule("Supportive", ("well done", "great", "proud", "strong", "support", "thank you", "god bless", "respect", "win")),
    StanceRule("Critical", ("shame", "liar", "dictator", "corrupt", "failure", "stop", "resign", "crimes", "genocide", "sellout")),
    StanceRule("Geopolitics / Influence", ("influence", "horn", "proxy", "agenda", "imperial", "expansion", "base", "port", "sea access")),
    StanceRule("Economy / Development", ("investment", "trade", "jobs", "economy", "development", "industry", "project", "growth")),
    StanceRule("Security / Conflict", ("war", "violence", "kill", "attack", "clash", "militia", "fano", "ola", "insurgency")),
]


def normalize_text(t: str) -> str:
    t = re.sub(r"http\S+", "", t)
    t = re.sub(r"@\w+", "", t)
    t = re.sub(r"#", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def bucket_stance(text: str) -> List[str]:
    t = normalize_text(text).lower()
    labels = []
    for rule in STANCE_RULES:
        if any(k in t for k in rule.keywords):
            labels.append(rule.label)
    if not labels:
        labels.append("Uncategorized")
    return labels


def cluster_narratives(texts: List[str], k: int = 5) -> Dict:
    """
    Light narrative clustering via TF-IDF + KMeans (optional).
    If sklearn isn't installed, returns an empty structure.
    """
    if not texts or TfidfVectorizer is None or KMeans is None:
        return {"enabled": False, "clusters": []}

    clean = [normalize_text(t) for t in texts]
    # Drop very short lines
    clean = [t for t in clean if len(t.split()) >= 4]
    if len(clean) < max(20, k * 5):
        return {"enabled": False, "clusters": []}

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=4000,
        ngram_range=(1, 2),
        min_df=2
    )
    X = vectorizer.fit_transform(clean)

    k = min(k, max(2, int(len(clean) ** 0.5)))  # adaptive k
    model = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels = model.fit_predict(X)

    # Get top terms per cluster
    terms = vectorizer.get_feature_names_out()
    centers = model.cluster_centers_
    clusters = []
    for ci in range(k):
        idxs = centers[ci].argsort()[::-1][:10]
        top_terms = [terms[i] for i in idxs]
        examples = [clean[i] for i, lab in enumerate(labels) if lab == ci][:5]
        clusters.append({
            "cluster_id": ci,
            "size": int((labels == ci).sum()),
            "top_terms": top_terms,
            "examples": examples
        })

    clusters.sort(key=lambda c: c["size"], reverse=True)
    return {"enabled": True, "clusters": clusters}


def summarize(replies: List[Dict]) -> Dict:
    texts = [r.get("text", "") for r in replies]
    langs = {}
    stance_counts = {}
    total = len(replies)

    for r in replies:
        lang = r.get("lang") or "unknown"
        langs[lang] = langs.get(lang, 0) + 1

        for lab in bucket_stance(r.get("text", "")):
            stance_counts[lab] = stance_counts.get(lab, 0) + 1

    # Narrative clustering (optional)
    narratives = cluster_narratives(texts, k=5)

    # Basic top stance percentages
    stance_sorted = sorted(stance_counts.items(), key=lambda x: x[1], reverse=True)
    top_stances = [
        {"label": lab, "count": cnt, "pct": round((cnt / total) * 100, 1) if total else 0.0}
        for lab, cnt in stance_sorted[:8]
    ]

    return {
        "total_replies_analyzed": total,
        "language_breakdown": langs,
        "stance_breakdown": stance_counts,
        "top_stances": top_stances,
        "narrative_clusters": narratives,
    }


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="X/Twitter post URL (must include /status/<id>)")
    ap.add_argument("--max", type=int, default=500, help="Max replies to fetch (default 500)")
    ap.add_argument("--out", default="out", help="Output directory (default ./out)")
    args = ap.parse_args()

    safe_mkdir(args.out)

    # 1) Parse tweet id
    tweet_id = extract_x_tweet_id(args.url)

    # 2) Fetch original tweet metadata
    tweet = get_tweet(tweet_id)
    tweet_data = tweet.get("data", {})
    original_text = tweet_data.get("text", "")
    created_at = tweet_data.get("created_at", "")
    metrics = tweet_data.get("public_metrics", {})

    # 3) Fetch replies (comments)
    replies = search_replies_by_conversation_id(tweet_id, max_total=args.max)

    # 4) Save raw replies
    if pd is not None:
        rows = []
        for r in replies:
            rows.append({
                "reply_id": r.get("id"),
                "created_at": r.get("created_at"),
                "lang": r.get("lang"),
                "text": r.get("text"),
                "like_count": (r.get("public_metrics") or {}).get("like_count"),
                "reply_count": (r.get("public_metrics") or {}).get("reply_count"),
                "retweet_count": (r.get("public_metrics") or {}).get("retweet_count"),
                "quote_count": (r.get("public_metrics") or {}).get("quote_count"),
                "stance_labels": "; ".join(bucket_stance(r.get("text", ""))),
            })
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, "replies.csv"), index=False)
    else:
        # fallback JSONL if pandas not installed
        with open(os.path.join(args.out, "replies.jsonl"), "w", encoding="utf-8") as f:
            for r in replies:
                r2 = dict(r)
                r2["stance_labels"] = bucket_stance(r.get("text", ""))
                f.write(json.dumps(r2, ensure_ascii=False) + "\n")

    # 5) Produce analysis
    analysis = summarize(replies)
    analysis["source_url"] = args.url
    analysis["original_tweet"] = {
        "tweet_id": tweet_id,
        "created_at": created_at,
        "text": original_text,
        "public_metrics": metrics,
    }

    # 6) Save analysis
    with open(os.path.join(args.out, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)

    print(f"Done.\n- Saved raw replies to: {os.path.join(args.out, 'replies.csv' if pd else 'replies.jsonl')}"
          f"\n- Saved analysis to: {os.path.join(args.out, 'analysis.json')}")


if __name__ == "__main__":
    main()
