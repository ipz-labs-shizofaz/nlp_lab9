import os

import requests

API = "https://api.github.com"
PAGE_SIZE = 100


def _headers():
    h = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _to_issue(it):
    return {
        "number": it["number"],
        "title": it.get("title") or "",
        "body": it.get("body") or "",
        "labels": [l["name"] for l in it.get("labels", [])],
        "comments": it.get("comments", 0),
        "reactions": it.get("reactions", {}).get("total_count", 0),
        "created_at": it.get("created_at"),
        "state": it.get("state"),
        "url": it.get("html_url"),
    }


def fetch_issues(repo, limit=50, state="all"):
    issues = []
    page = 1
    while len(issues) < limit:
        r = requests.get(
            f"{API}/repos/{repo}/issues",
            params={"state": state, "per_page": PAGE_SIZE, "page": page},
            headers=_headers(),
            timeout=30,
        )
        if r.status_code == 403:
            reset = r.headers.get("X-RateLimit-Reset", "unknown")
            raise SystemExit(
                f"GitHub rate limit exceeded. Resets at {reset}. "
                f"Set GITHUB_TOKEN to raise limit."
            )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        for it in batch:
            # GitHub returns PRs from the issues endpoint too.
            if "pull_request" in it:
                continue
            issues.append(_to_issue(it))
            if len(issues) >= limit:
                break
        page += 1
    return issues
