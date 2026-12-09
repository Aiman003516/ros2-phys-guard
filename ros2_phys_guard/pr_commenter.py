"""GitHub Pull Request inline review & summary comment publisher."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from ros2_phys_guard.ai_reviewer import AIReview
from ros2_phys_guard.models import Finding, ScanReport

HttpPostFn = Callable[[str, dict, dict], Tuple[int, str]]


def _default_post(url: str, headers: dict, payload: dict) -> Tuple[int, str]:
    resp = requests.post(url, headers=headers, json=payload, timeout=20)
    return resp.status_code, resp.text


def _relative_repo_path(file_path: str, workspace_root: str) -> str:
    try:
        return Path(file_path).resolve().relative_to(Path(workspace_root).resolve()).as_posix()
    except ValueError:
        return Path(file_path).as_posix().lstrip("./")


def _format_inline_body(finding: Finding, review: Optional[AIReview]) -> str:
    body = (
        f"**[PhysGuard `{finding.rule_id}` | {finding.severity.value.upper()}]** {finding.message}\n\n"
        f"**Fix guidance:** {finding.suggestion}"
    )
    if review:
        status = "Confirmed" if review.is_true_positive else "Needs human check"
        body += f"\n\n**Hybrid AI ({review.model}, {status}):** {review.explanation}"
        if review.fixed_code:
            body += f"\n```suggestion\n{review.fixed_code}\n```"
    return body


def load_pr_context_from_env() -> Optional[Tuple[str, int, str, str]]:
    """Read (repo_full_name, pr_number, head_sha, workspace) from GitHub Actions environment."""
    event_path = os.environ.get("GITHUB_EVENT_PATH", "").strip()
    if not event_path or not Path(event_path).is_file():
        return None
    try:
        ev = json.loads(Path(event_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    pr = ev.get("pull_request")
    repo = (ev.get("repository") or {}).get("full_name") or os.environ.get("GITHUB_REPOSITORY", "")
    if not isinstance(pr, dict) or not repo:
        return None

    pr_num = pr.get("number")
    head_sha = (pr.get("head") or {}).get("sha", "")
    workspace = os.environ.get("GITHUB_WORKSPACE", ".")
    if not pr_num or not head_sha:
        return None
    return str(repo), int(pr_num), str(head_sha), str(workspace)


def publish_pr_review(
    report: ScanReport,
    reviews: Dict[int, AIReview],
    markdown_summary: str,
    token: Optional[str] = None,
    pr_context: Optional[Tuple[str, int, str, str]] = None,
    post_fn: Optional[HttpPostFn] = None,
) -> str:
    """Publish inline PR line reviews on GitHub, falling back to an issue comment if needed."""
    gh_token = (token or os.environ.get("GITHUB_TOKEN", "")).strip()
    ctx = pr_context or load_pr_context_from_env()
    if not gh_token or not ctx:
        return "skipped (not inside a GitHub PR with GITHUB_TOKEN)"

    repo, pr_num, head_sha, workspace = ctx
    do_post = post_fn or _default_post
    headers = {
        "Authorization": f"Bearer {gh_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    if not report.findings:
        return "skipped (0 findings)"

    comments: List[Dict[str, Any]] = []
    for idx, f in enumerate(report.findings[:25]):
        comments.append(
            {
                "path": _relative_repo_path(f.file_path, workspace),
                "line": max(1, int(f.line)),
                "side": "RIGHT",
                "body": _format_inline_body(f, reviews.get(idx)),
            }
        )

    review_url = f"https://api.github.com/repos/{repo}/pulls/{pr_num}/reviews"
    review_payload = {
        "commit_id": head_sha,
        "event": "COMMENT",
        "body": "PhysGuard automated physical-semantics verification results:",
        "comments": comments,
    }
    status, _ = do_post(review_url, headers, review_payload)
    if 200 <= status < 300:
        return f"inline_review_posted ({len(comments)} comments)"

    # GitHub returns 422 when a finding line sits outside the PR diff hunk -> post summary PR comment cleanly
    issue_url = f"https://api.github.com/repos/{repo}/issues/{pr_num}/comments"
    status2, err2 = do_post(issue_url, headers, {"body": markdown_summary})
    if 200 <= status2 < 300:
        return "summary_comment_posted"
    return f"failed (review_http={status}, comment_http={status2}: {err2[:120]})"
