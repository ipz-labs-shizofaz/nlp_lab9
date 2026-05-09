import json
from collections import Counter

from rich.console import Console
from rich.table import Table

_console = Console()

_LABEL_COLORS = {
    "bug": "red",
    "feature": "cyan",
    "question": "yellow",
    "other": "white",
    "spam": "dim",
}

_BUCKET_COLORS = {
    "critical": "bold red",
    "high": "red",
    "medium": "yellow",
    "low": "green",
}


def _truncate(s, n):
    s = (s or "").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def print_table(results):
    table = Table(title="GitHub Issue Classification", show_lines=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Title", overflow="fold")
    table.add_column("Label")
    table.add_column("Conf", justify="right")
    table.add_column("Priority")
    table.add_column("Score", justify="right")
    table.add_column("Sentiment")
    table.add_column("Tags", overflow="fold")
    table.add_column("Dup", justify="right")

    for r in results:
        label = r["label"]
        bucket = r["priority_bucket"]
        table.add_row(
            str(r["number"]),
            _truncate(r["title"], 60),
            f"[{_LABEL_COLORS.get(label, 'white')}]{label}[/]",
            f"{r['confidence']:.2f}",
            f"[{_BUCKET_COLORS.get(bucket, 'white')}]{bucket}[/]",
            f"{r['priority']:.2f}",
            r["sentiment_label"],
            ", ".join(r["tags"]) if r["tags"] else "-",
            "" if r["dup_group"] is None else f"G{r['dup_group']}",
        )
    _console.print(table)


def print_summary(results):
    labels = Counter(r["label"] for r in results)
    buckets = Counter(r["priority_bucket"] for r in results)
    dup_groups = len({r["dup_group"] for r in results if r["dup_group"] is not None})

    _console.print()
    _console.print(f"[bold]Total issues:[/] {len(results)}")
    _console.print(f"[bold]Labels:[/] {dict(labels)}")
    _console.print(f"[bold]Priority:[/] {dict(buckets)}")
    _console.print(f"[bold]Duplicate groups detected:[/] {dup_groups}")


def dump_json(results, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    _console.print(f"[green]Wrote[/] {path}")
