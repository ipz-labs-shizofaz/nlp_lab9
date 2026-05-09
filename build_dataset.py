import argparse
import csv
import os
import random
import re
import sys

import requests

from config import TRAINING_CSV

API = "https://api.github.com"
PAGE_SIZE = 100

SOURCES = [
    (
        "cli/cli",
        {
            "bug": "bug",
            "enhancement": "feature",
            "documentation": "other",
            "question": "question",
        },
    ),
    (
        "expressjs/express",
        {
            "bug": "bug",
            "enhancement": "feature",
            "question": "question",
            "docs": "other",
        },
    ),
    (
        "golang/go",
        {
            "bug": "bug",
            "proposal": "feature",
            "question": "question",
            "documentation": "other",
        },
    ),
    (
        "microsoft/TypeScript",
        {
            "bug": "bug",
            "feature request": "feature",
            "question": "question",
            "docs": "other",
        },
    ),
    (
        "astral-sh/ruff",
        {
            "bug": "bug",
            "enhancement": "feature",
            "question": "question",
            "documentation": "other",
        },
    ),
    (
        "django/django",
        {
            "bug": "bug",
            "new feature": "feature",
            "question": "question",
            "docs": "other",
        },
    ),
    (
        "facebook/react",
        {
            "type: bug": "bug",
            "type: feature request": "feature",
            "type: question": "question",
            "docs": "other",
        },
    ),
]

_CLEAN = re.compile(r"```.*?```|`[^`]+`|https?://\S+|<[^>]+>", re.DOTALL)


def _headers():
    h = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _clean_text(text):
    text = _CLEAN.sub(" ", text or "")
    return " ".join(text.split())[:500]


def _fetch_label_page(repo, gh_label, page):
    r = requests.get(
        f"{API}/repos/{repo}/issues",
        params={
            "state": "all",
            "per_page": PAGE_SIZE,
            "page": page,
            "labels": gh_label,
        },
        headers=_headers(),
        timeout=30,
    )
    if r.status_code in (403, 422):
        return None, r.status_code
    r.raise_for_status()
    return r.json(), 200


def fetch_repo(repo, label_map, per_label=80):
    results = {lbl: [] for lbl in set(label_map.values())}
    seen = set()

    our_to_gh = {}
    for gh_substr, our_lbl in label_map.items():
        our_to_gh.setdefault(our_lbl, []).append(gh_substr)

    for our_lbl, gh_substrs in our_to_gh.items():
        if len(results[our_lbl]) >= per_label:
            continue
        for gh_label in gh_substrs:
            page = 1
            while len(results[our_lbl]) < per_label:
                batch, status = _fetch_label_page(repo, gh_label, page)
                if status == 403:
                    print("  Rate-limited. Set GITHUB_TOKEN.", file=sys.stderr)
                    return results
                if not batch:
                    break

                for it in batch:
                    if "pull_request" in it:
                        continue
                    num = it["number"]
                    if num in seen:
                        continue
                    seen.add(num)

                    title = (it.get("title") or "").strip()
                    body = _clean_text(it.get("body") or "")
                    if not title or len(title) < 8:
                        continue

                    text = f"{title}. {body}" if body else title
                    results[our_lbl].append(text)
                    if len(results[our_lbl]) >= per_label:
                        break

                page += 1
                if page > 10:
                    break

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=80)
    args = ap.parse_args()

    rows = []
    counts = {}

    for repo, label_map in SOURCES:
        print(f"Fetching {repo}...")
        data = fetch_repo(repo, label_map, per_label=args.per_label)
        for lbl, texts in data.items():
            print(f"  {lbl}: {len(texts)}")
            rows.extend((t, lbl) for t in texts)
            counts[lbl] = counts.get(lbl, 0) + len(texts)

    random.seed(42)
    random.shuffle(rows)

    TRAINING_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAINING_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows(rows)

    print(f"\nWrote {len(rows)} rows → {TRAINING_CSV}")
    print("Distribution:", counts)


if __name__ == "__main__":
    main()
