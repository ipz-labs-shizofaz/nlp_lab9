import argparse
import sys

from rich.console import Console

import classifier
import github_client
import keywords
import preprocessing
import reporter
import sentiment
import similarity
from config import DUPLICATE_THRESHOLD, REPORT_JSON
from prioritizer import bucket, score

_console = Console()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--state", default="all", choices=["open", "closed", "all"])
    p.add_argument("--dup-threshold", type=float, default=DUPLICATE_THRESHOLD)
    p.add_argument("--eval", action="store_true")
    p.add_argument("--retrain", action="store_true")
    return p.parse_args()


def _build_result(issue, prep, cls, sent, tags, gid, priority):
    return {
        "number": issue["number"],
        "title": issue["title"],
        "url": issue["url"],
        "state": issue["state"],
        "label": cls["label"],
        "confidence": cls["confidence"],
        "model_label": cls.get("model_label"),
        "model_confidence": cls.get("model_confidence"),
        "scores": cls.get("scores"),
        "rule_label": cls.get("rule_label"),
        "rule_strength": cls.get("rule_strength"),
        "override_reason": cls.get("override_reason"),
        "rule_hits": cls.get("rule_hits", []),
        "sentiment_label": sent["label"],
        "sentiment_severity": sent["severity"],
        "severity_hit": sent["severity_hit"],
        "vader_compound": sent["vader_compound"],
        "textblob_polarity": sent["textblob_polarity"],
        "tags": tags,
        "dup_group": gid,
        "priority": priority,
        "priority_bucket": bucket(priority),
        "is_spam": prep["is_spam"],
        "comments": issue["comments"],
        "reactions": issue["reactions"],
        "github_labels": issue["labels"],
    }


def run_pipeline(issues, dup_threshold):
    _console.print("[dim]Loading spaCy...[/]")
    nlp = preprocessing.load_nlp()
    _console.print("[dim]Loading classifier...[/]")
    clf = classifier.load_or_train()
    _console.print("[dim]Loading embeddings...[/]")
    embedder = similarity.load_model()

    _console.print(f"[dim]Processing {len(issues)} issues...[/]")
    prepared = [preprocessing.prepare(i) for i in issues]

    embeddings = similarity.embed([p["cleaned"] for p in prepared], embedder)
    dup_groups = similarity.find_duplicates(embeddings, threshold=dup_threshold)
    group_ids = similarity.assign_group_ids(len(issues), dup_groups)

    results = []
    for issue, prep, gid in zip(issues, prepared, group_ids):
        cls = classifier.classify(prep["title"], prep["clf_text"], clf)
        sent = sentiment.analyze(prep["cleaned"])
        tags = keywords.extract_tags(prep["cleaned"], nlp)

        if prep["is_spam"]:
            cls = {**cls, "label": "spam"}

        priority = score(
            {
                "label": cls["label"],
                "confidence": cls["confidence"],
                "severity": sent["severity"],
                "severity_hit": sent["severity_hit"],
                "comments": issue["comments"],
                "reactions": issue["reactions"],
                "body_length": len(prep["body"]),
                "is_spam": prep["is_spam"],
            }
        )

        results.append(_build_result(issue, prep, cls, sent, tags, gid, priority))

    results.sort(key=lambda r: r["priority"], reverse=True)
    return results


def main():
    args = parse_args()

    if args.eval:
        _console.print("[bold]Held-out evaluation on training data:[/]")
        print(classifier.evaluate())
        return 0

    if args.retrain:
        _console.print("[dim]Retraining classifier...[/]")
        classifier.train()

    if not args.repo:
        _console.print("[red]--repo is required (e.g. --repo pallets/flask)[/]")
        return 2

    _console.print(
        f"[bold]Fetching issues from[/] {args.repo} (limit={args.limit}, state={args.state})"
    )
    issues = github_client.fetch_issues(args.repo, limit=args.limit, state=args.state)
    if not issues:
        _console.print("[yellow]No issues found.[/]")
        return 0

    results = run_pipeline(issues, dup_threshold=args.dup_threshold)
    reporter.print_table(results)
    reporter.print_summary(results)
    reporter.dump_json(results, REPORT_JSON)

    return 0


if __name__ == "__main__":
    sys.exit(main())
