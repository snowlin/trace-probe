"""HTML text escaping and safe inline JSON serialization (PRD v1.4 F4.2)."""
from __future__ import annotations

import html
import json
from typing import Any


def escape_html(text: str) -> str:
    """Escape untrusted text for safe HTML context."""
    return html.escape(str(text), quote=True)


def safe_inline_json(obj: Any) -> str:
    """Serialize JSON safely for inline embedding inside an HTML <script> element.

    PRD v1.4 F4.2 requirement:
    HTML parsers terminate a <script> element upon seeing `</script>` regardless of the
    `type` attribute (including `type="application/json"`). Therefore we escape EVERY `<`
    as `\\u003c` (neutralizing `</script>`, `<script>`, and `<!--`), plus JS line
    separators U+2028 / U+2029. Standard `JSON.parse()` restores byte-for-byte identical strings.
    """
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
