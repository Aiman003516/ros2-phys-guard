"""Command-line interface for ros2-phys-guard (terminal, JSON, and GitHub PR markdown)."""

from __future__ import annotations

import dataclasses
import json
import os
from enum import Enum
from pathlib import Path
from typing import Dict, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ros2_phys_guard.ai_reviewer import AIReview, DEFAULT_GEMINI_MODEL, review_findings_with_ai
from ros2_phys_guard.models import ScanReport, Severity
from ros2_phys_guard.pr_commenter import publish_pr_review
from ros2_phys_guard.scanner import scan_path

app = typer.Typer(
    help="PhysGuard: Deterministic coordinate-frame, quaternion, and physical-unit PR gate for ROS 2."
)
console = Console()


class OutputFormat(str, Enum):
    TERMINAL = "terminal"
    JSON = "json"
    MARKDOWN = "markdown"


def format_markdown_report(report: ScanReport, reviews: Optional[Dict[int, AIReview]] = None) -> str:
    """Render scan findings as a GitHub Pull Request review comment."""
    counts = report.summary_by_severity()
    reviews = reviews or {}
    lines = [
        "## PhysGuard ROS 2 Physical Semantics Report",
        "",
        f"- **Target:** `{report.root_path}`",
        f"- **Source files scanned:** {report.files_scanned}",
        f"- **URDF frames indexed:** {len(report.urdf.links)} (from {len(report.urdf.source_files)} file(s))",
        f"- **Findings:** {len(report.findings)} "
        f"(critical: {counts['critical']}, high: {counts['high']}, medium: {counts['medium']}, low: {counts['low']})",
        "",
    ]
    if not report.findings:
        lines.append("No quaternion, coordinate-frame, or physical-unit violations detected.")
        return "\n".join(lines)

    lines.append("| Severity | Rule | Location | Issue & Fix |")
    lines.append("|---|---|---|---|")
    for f in report.findings:
        loc = f"`{Path(f.file_path).name}:{f.line}`"
        detail = f"{f.message}<br>**Fix:** {f.suggestion}"
        lines.append(f"| **{f.severity.value.upper()}** | `{f.rule_id}` | {loc} | {detail} |")

    if reviews:
        lines.append("")
        lines.append("### Hybrid AI Review & Patch Suggestions")
        for idx, rev in sorted(reviews.items()):
            f = report.findings[idx]
            status = "Confirmed" if rev.is_true_positive else "Needs human check (possible benign pattern)"
            lines.append(f"- **`{f.rule_id}` `{Path(f.file_path).name}:{f.line}` ({status} via `{rev.model}`):** {rev.explanation}")
            if rev.fixed_code:
                lines.append("```suggestion")
                lines.append(rev.fixed_code)
                lines.append("```")
    return "\n".join(lines)


def format_json_report(report: ScanReport, reviews: Optional[Dict[int, AIReview]] = None) -> str:
    """Serialize scan report to JSON for CI artifacts or downstream LLM repair."""
    reviews = reviews or {}
    finding_items = []
    for idx, f in enumerate(report.findings):
        item = {
            **dataclasses.asdict(f),
            "severity": f.severity.value,
            "category": f.category.value,
        }
        if idx in reviews:
            item["ai_review"] = dataclasses.asdict(reviews[idx])
        finding_items.append(item)

    payload = {
        "root_path": report.root_path,
        "files_scanned": report.files_scanned,
        "blocking_count": report.blocking_count,
        "urdf_links": sorted(report.urdf.links),
        "summary": report.summary_by_severity(),
        "findings": finding_items,
    }
    return json.dumps(payload, indent=2)


def _print_terminal(report: ScanReport, reviews: Optional[Dict[int, AIReview]] = None) -> None:
    counts = report.summary_by_severity()
    reviews = reviews or {}
    console.print(
        f"[bold]PhysGuard[/bold] scanned [cyan]{report.files_scanned}[/cyan] source file(s), "
        f"indexed [cyan]{len(report.urdf.links)}[/cyan] URDF frame(s)."
    )
    if not report.findings:
        console.print("[green]PASS:[/green] 0 physical-semantics violations found.")
        return

    table = Table(title="Physical-Semantics Findings", show_lines=True)
    table.add_column("Sev", style="bold")
    table.add_column("Rule")
    table.add_column("File:Line")
    table.add_column("Message & Suggestion")

    sev_color = {
        Severity.CRITICAL: "red",
        Severity.HIGH: "bright_red",
        Severity.MEDIUM: "yellow",
        Severity.LOW: "blue",
    }
    for idx, f in enumerate(report.findings):
        color = sev_color[f.severity]
        msg_block = f"{escape(f.message)}\n[dim]Fix: {escape(f.suggestion)}[/dim]"
        if idx in reviews:
            rev = reviews[idx]
            msg_block += f"\n[cyan]AI ({escape(rev.model)}): {escape(rev.explanation)}[/cyan]"
            if rev.fixed_code:
                msg_block += f"\n[green]Patch: {escape(rev.fixed_code)}[/green]"
        table.add_row(
            f"[{color}]{f.severity.value.upper()}[/{color}]",
            escape(f.rule_id),
            escape(f"{f.file_path}:{f.line}"),
            msg_block,
        )
    console.print(table)
    console.print(
        f"Summary -> critical={counts['critical']}, high={counts['high']}, "
        f"medium={counts['medium']}, low={counts['low']}"
    )


@app.command()
def scan(
    path: Path = typer.Argument(..., exists=True, help="ROS 2 repository directory or file to scan."),
    fmt: OutputFormat = typer.Option(OutputFormat.TERMINAL, "--format", "-f", help="Output format."),
    fail_on_blocking: bool = typer.Option(
        True, "--fail-on-blocking/--no-fail", help="Exit with code 1 when critical/high findings exist."
    ),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Optional path to write report output."),
    with_ai: bool = typer.Option(
        False, "--with-ai", help="Run optional Gemini contextual verification & diff suggestions on findings."
    ),
    ai_model: str = typer.Option(DEFAULT_GEMINI_MODEL, "--ai-model", help="Gemini model for `--with-ai`."),
    post_pr_comment: bool = typer.Option(
        False, "--post-pr-comment", help="Post inline GitHub PR review comments using GITHUB_TOKEN."
    ),
) -> None:
    """Scan a ROS 2 repository for quaternion, coordinate-frame, and physical-unit bugs."""
    report = scan_path(path)
    reviews: Dict[int, AIReview] = {}
    if with_ai and report.findings:
        if os.environ.get("GEMINI_API_KEY", "").strip():
            reviews = review_findings_with_ai(report, model_name=ai_model)
        else:
            console.print("[yellow]Warning:[/yellow] --with-ai skipped because GEMINI_API_KEY is not set.")

    if fmt == OutputFormat.JSON:
        rendered = format_json_report(report, reviews)
        if out:
            out.write_text(rendered, encoding="utf-8")
        else:
            typer.echo(rendered)
    elif fmt == OutputFormat.MARKDOWN:
        rendered = format_markdown_report(report, reviews)
        if out:
            out.write_text(rendered, encoding="utf-8")
        else:
            typer.echo(rendered)
    else:
        _print_terminal(report, reviews)
        if out:
            out.write_text(format_markdown_report(report, reviews), encoding="utf-8")

    if post_pr_comment:
        md_summary = format_markdown_report(report, reviews)
        status_msg = publish_pr_review(report, reviews, md_summary)
        console.print(f"[dim]PR comment status: {escape(status_msg)}[/dim]")

    if fail_on_blocking and report.blocking_count > 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
