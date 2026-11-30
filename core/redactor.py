"""Sensitive credential, local path, and localized Chinese PII redaction engine (PRD v1.4 F4.1/F5)."""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, Mapping, Tuple

# F5 Collection Whitelist: only explicitly allowed non-sensitive headers may ever be stored
ALLOWED_INGEST_HEADERS = frozenset({
    "content-type",
    "content-length",
    "accept",
    "x-request-id",
    "cache-control",
})

_SK_KEY_RE = re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{16,}\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_HEADER_SECRET_RE = re.compile(
    r"(?im)^(\s*(?:Authorization|Cookie|Set-Cookie|X-Api-Key)\s*:\s*)(.+)$"
)
_KV_SECRET_RE = re.compile(
    r"""(?i)(["']?(?:api[_\-]?key|access[_\-]?token|refresh[_\-]?token|secret[_\-]?key|client[_\-]?secret|password|cookie)["']?\s*[:=]\s*["']?)([A-Za-z0-9\-._~+/=]{8,})(["']?)"""
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_MAC_LINUX_USER_RE = re.compile(r"(/(?:Users|home)/)([^/\s\"'\\]+)")
_WIN_USER_RE = re.compile(r"([A-Za-z]:\\Users\\)([^\\\s\"']+)")
_CN_MOBILE_RE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
_CN_ID_CANDIDATE_RE = re.compile(
    r"(?<!\d)([1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx])(?!\d)"
)
_BANK_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)((?:4|5|62|35|37)\d{14,17})(?!\d)")

_ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_ID_CHECK_MAP = "10X98765432"


def filter_allowed_headers(headers: Mapping[str, str]) -> Dict[str, str]:
    """Whitelist non-sensitive headers at ingestion boundary (F5)."""
    return {
        k.lower(): str(v)
        for k, v in headers.items()
        if k.lower() in ALLOWED_INGEST_HEADERS
    }


def _valid_cn_id_card(code: str) -> bool:
    if len(code) != 18 or not code[:17].isdigit():
        return False
    total = sum(int(code[i]) * _ID_WEIGHTS[i] for i in range(17))
    expected = _ID_CHECK_MAP[total % 11]
    return code[17].upper() == expected


def _valid_luhn(digits: str) -> bool:
    if not digits.isdigit() or not (16 <= len(digits) <= 19):
        return False
    total = 0
    rev = digits[::-1]
    for i, ch in enumerate(rev):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


class Redactor:
    """Regex redaction engine covering standard credentials, local paths, and Chinese PII."""

    def __init__(self) -> None:
        self.stats: Dict[str, int] = {}

    def _bump(self, category: str, count: int = 1) -> None:
        if count > 0:
            self.stats[category] = self.stats.get(category, 0) + count

    def redact_text(self, text: str) -> str:
        if not text:
            return text
        out = text

        out, n = _SK_KEY_RE.subn("[REDACTED_API_KEY]", out)
        self._bump("sk_key", n)

        out, n = _BEARER_RE.subn("Bearer [REDACTED_TOKEN]", out)
        self._bump("bearer_token", n)

        out, n = _HEADER_SECRET_RE.subn(r"\1[REDACTED_HEADER]", out)
        self._bump("sensitive_header", n)

        out, n = _KV_SECRET_RE.subn(r"\1[REDACTED_SECRET]\3", out)
        self._bump("kv_secret", n)

        out, n = _EMAIL_RE.subn("[REDACTED_EMAIL]", out)
        self._bump("email", n)

        out, n = _MAC_LINUX_USER_RE.subn(r"\1<user>", out)
        self._bump("user_path", n)

        out, n = _WIN_USER_RE.subn(r"\1<user>", out)
        self._bump("user_path", n)

        def _mask_cn_id(m: re.Match) -> str:
            val = m.group(1)
            if _valid_cn_id_card(val):
                self._bump("cn_id_card", 1)
                return f"{val[:4]}**********{val[-4:]}"
            return val

        out = _CN_ID_CANDIDATE_RE.sub(_mask_cn_id, out)

        def _mask_bank_card(m: re.Match) -> str:
            val = m.group(1)
            if _valid_luhn(val):
                self._bump("bank_card", 1)
                return f"{val[:4]}********{val[-4:]}"
            return val

        out = _BANK_CARD_CANDIDATE_RE.sub(_mask_bank_card, out)

        out, n = _CN_MOBILE_RE.subn(r"\1****\2", out)
        self._bump("cn_mobile", n)

        return out

    def redact_obj(self, obj: Any) -> Any:
        """Recursively redact strings inside JSON-serializable dicts/lists."""
        if isinstance(obj, str):
            return self.redact_text(obj)
        if isinstance(obj, list):
            return [self.redact_obj(item) for item in obj]
        if isinstance(obj, dict):
            result: Dict[str, Any] = {}
            for k, v in obj.items():
                if k == "payload_json" and isinstance(v, str):
                    try:
                        parsed = json.loads(v)
                        result[k] = json.dumps(self.redact_obj(parsed), ensure_ascii=False)
                    except json.JSONDecodeError:
                        result[k] = self.redact_text(v)
                else:
                    result[k] = self.redact_obj(v)
            return result
        return copy.deepcopy(obj)


def redact_session_detail(detail: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    r = Redactor()
    redacted = r.redact_obj(detail)
    return redacted, dict(r.stats)
