"""Conservative cleanup for text extracted from PDF pages."""

from __future__ import annotations

import re

_MOJIBAKE_REPLACEMENTS = {
    "â€™": "’",
    "â€˜": "‘",
    "â€œ": "“",
    "â€\u009d": "”",
    "â€“": "–",
    "â€”": "—",
    "â€¦": "…",
    "Â°": "°",
    "Â ": " ",
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}


def clean_text(text: str) -> str:
    """Normalize whitespace and common PDF artifacts without rewriting content."""
    for artifact, replacement in _MOJIBAKE_REPLACEMENTS.items():
        text = text.replace(artifact, replacement)

    text = text.replace("\ufeff", "").replace("\u00ad", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")

    cleaned_lines: list[str] = []
    previous_line: str | None = None
    for raw_line in text.split("\n"):
        line = re.sub(r"[^\S\n]+", " ", raw_line).strip()
        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            previous_line = None
            continue

        # Repeated adjacent lines are a common artifact in the current PDF corpus.
        if line == previous_line:
            continue
        cleaned_lines.append(line)
        previous_line = line

    while cleaned_lines and not cleaned_lines[-1]:
        cleaned_lines.pop()

    return "\n".join(cleaned_lines)
