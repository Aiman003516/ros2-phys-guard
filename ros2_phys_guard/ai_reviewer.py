"""Hybrid Gemini contextual reviewer and minimal fix-diff suggester.

Sends only localized snippets (+/- 12 lines) and URDF frame lists—never full repositories—
to verify context and generate drop-in patch suggestions while keeping deterministic safety
gates intact.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import requests

from ros2_phys_guard.models import Finding, ScanReport, Severity

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

ModelCaller = Callable[[str, str], str]


@dataclass(frozen=True)
class AIReview:
    """Structured review and suggested patch attached to a deterministic finding."""

    is_true_positive: bool
    explanation: str
    fixed_code: str
    model: str


def _extract_context_window(file_path: str, target_line: int, radius: int = 12) -> str:
    """Read only the local line window around a finding to preserve code privacy."""
    try:
        lines = Path(file_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    start = max(1, target_line - radius)
    end = min(len(lines), target_line + radius)
    numbered = [f"{ln}: {lines[ln - 1]}" for ln in range(start, end + 1)]
    return "\n".join(numbered)


def _build_prompt(finding: Finding, context_snippet: str, urdf_links: List[str]) -> str:
    urdf_preview = ", ".join(urdf_links[:40]) if urdf_links else "none"
    return (
        "You are a senior ROS 2 robotics & control safety reviewer.\n"
        "Review ONLY this localized finding from a deterministic AST/YAML analyzer and respond in strict JSON.\n\n"
        f"Rule ID: {finding.rule_id} ({finding.category.value}, severity={finding.severity.value})\n"
        f"Flagged line: {finding.line}\n"
        f"Deterministic message: {finding.message}\n"
        f"Known URDF links: [{urdf_preview}]\n\n"
        f"Code window:\n```\n{context_snippet}\n```\n\n"
        "Return ONLY valid JSON with keys:\n"
        '{"is_true_positive": true/false, "explanation": "concise 1-2 sentence technical note", '
        '"fixed_code": "exact replacement line(s) preserving indentation for the flagged line only, empty string if false positive"}'
    )


def _parse_json_response(raw_text: str) -> Optional[dict]:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _default_gemini_caller(model_name: str, prompt: str) -> str:
    """Invoke Gemini REST API using x-goog-api-key header with transient 429/5xx retry."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    clean_model = model_name.removeprefix("models/")
    url = f"{_GEMINI_API_BASE}/{clean_model}:generateContent"
    gen_cfg: Dict[str, object] = {
        "responseMimeType": "application/json",
    }
    if "lite" not in clean_model.lower():
        gen_cfg["temperature"] = 0.1
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    last_err = ""
    for attempt in range(3):
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        if resp.ok:
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return ""
            parts = (candidates[0].get("content") or {}).get("parts") or []
            return "".join(str(p.get("text", "")) for p in parts)
        last_err = f"Gemini API HTTP {resp.status_code}: {resp.text[:240]}"
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            time.sleep(1.5 * (attempt + 1))
            continue
        break
    raise RuntimeError(last_err)


def review_findings_with_ai(
    report: ScanReport,
    model_name: Optional[str] = None,
    caller: Optional[ModelCaller] = None,
    max_items: int = 10,
) -> Dict[int, AIReview]:
    """Run Gemini contextual review on up to `max_items` findings.

    Returns a mapping from finding index in `report.findings` to `AIReview`.
    Deterministic CRITICAL findings are never suppressed automatically even if AI doubts context.
    """
    chosen_model = model_name or os.environ.get("PHYSGUARD_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    invoke = caller or _default_gemini_caller
    urdf_links = sorted(report.urdf.links)
    reviews: Dict[int, AIReview] = {}

    for idx, finding in enumerate(report.findings[:max_items]):
        ctx = _extract_context_window(finding.file_path, finding.line)
        if not ctx:
            continue
        prompt = _build_prompt(finding, ctx, urdf_links)
        try:
            raw = invoke(chosen_model, prompt)
        except Exception as exc:
            print(f"[PhysGuard AI warning] {finding.rule_id} skipped: {exc}", file=sys.stderr)
            continue
        parsed = _parse_json_response(raw)
        if not parsed:
            continue

        ai_tp = bool(parsed.get("is_true_positive", True))
        # Safety guardrail (NAZAHA principle): deterministic CRITICAL findings cannot be dismissed blindly.
        if finding.severity == Severity.CRITICAL:
            ai_tp = True

        reviews[idx] = AIReview(
            is_true_positive=ai_tp,
            explanation=str(parsed.get("explanation", "")).strip(),
            fixed_code=str(parsed.get("fixed_code", "")).rstrip(),
            model=chosen_model,
        )

    return reviews
