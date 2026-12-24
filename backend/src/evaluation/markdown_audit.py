"""Heuristic markdown checks for assistant replies (after backend normalization).

Use in pytest golden sets, offline eval scripts, or CI. Findings are advisory;
pair with human review and task-specific rubrics (see docs/prompt-response-eval-framework.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class MarkdownAuditIssue:
    code: str
    message: str
    severity: str  # "warn" | "info"


@dataclass
class MarkdownAuditReport:
    issues: list[MarkdownAuditIssue] = field(default_factory=list)

    @property
    def warnings(self) -> list[MarkdownAuditIssue]:
        return [i for i in self.issues if i.severity == "warn"]


def audit_assistant_markdown(text: str) -> MarkdownAuditReport:
    """Return structural markdown issues that often break ReactMarkdown + GFM."""
    issues: list[MarkdownAuditIssue] = []
    if not (text or "").strip():
        return MarkdownAuditReport(issues=[])

    # Same-line colon / semicolon then bullet (GFM often fails to start a list).
    for i, line in enumerate(text.splitlines(), start=1):
        # GFM list must start on its own line after ":" / ";" (covers `-` and `*` markers).
        if re.search(r"[:;]\s+[-*]\s+", line) and "|" not in line:
            issues.append(
                MarkdownAuditIssue(
                    code="inline_list_after_colon",
                    message=f"Line {i}: list marker on same line as ':' / ';' — prefer blank line before list.",
                    severity="warn",
                )
            )

    # ATX heading glued to table on one line.
    for i, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if re.match(r"^#{2,6}\s", s) and "|" in s and not s.startswith("|"):
            issues.append(
                MarkdownAuditIssue(
                    code="heading_same_line_table",
                    message=f"Line {i}: heading and table row on one line — split with blank line.",
                    severity="warn",
                )
            )

    # Pipe rows without a separator row (common broken table).
    lines = text.splitlines()
    j = 0
    while j < len(lines):
        row = lines[j].strip()
        if row.startswith("|") and row.endswith("|") and "---" not in row:
            if j + 1 < len(lines):
                nxt = lines[j + 1].strip()
                if nxt.startswith("|") and "---" not in nxt and not re.match(r"^\|[\s\-:|]+\|\s*$", nxt):
                    issues.append(
                        MarkdownAuditIssue(
                            code="table_missing_separator",
                            message=f"Line {j + 1}: pipe row not followed by GFM separator (| --- | ...).",
                            severity="warn",
                        )
                    )
            j += 1
            continue
        j += 1

    # Whole answer wrapped in a fence (system prompt forbids this).
    stripped = text.strip()
    if stripped.startswith("```"):
        issues.append(
            MarkdownAuditIssue(
                code="fenced_whole_answer",
                message="Response starts with ``` — strip outer fence for chat UI.",
                severity="warn",
            )
        )

    # Odd number of ``` might indicate unclosed fence (heuristic).
    if text.count("```") % 2 == 1:
        issues.append(
            MarkdownAuditIssue(
                code="possible_unclosed_fence",
                message="Odd count of ``` — verify code fences are closed.",
                severity="info",
            )
        )

    return MarkdownAuditReport(issues=issues)
