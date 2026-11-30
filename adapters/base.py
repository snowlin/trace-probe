"""BaseLogAdapter: shared local-file incremental scan, dedup, and recovery contract (PRD v1.4 F1.6/F1.7)."""
from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.schema import (
    EvidenceStatus,
    FileCursor,
    ScanError,
    SessionRecord,
    SpanRecord,
    TurnRecord,
)
from core.storage import TraceStorage


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:32]


def _read_first_and_last_line_hashes(path: Path, file_size: int) -> Tuple[str, str]:
    """Read lightweight first-line and last-line digests without hashing whole huge files (F1.6)."""
    if file_size <= 0:
        return "", ""
    with open(path, "rb") as fh:
        first_line = fh.readline()
        first_hash = _sha256_bytes(first_line) if first_line else ""
        # Seek near EOF (last 8KB window) to capture the last line hash in O(1)
        window = min(file_size, 8192)
        fh.seek(file_size - window)
        tail = fh.read(window)
        lines = [ln for ln in tail.splitlines(keepends=True) if ln.strip()]
        last_hash = _sha256_bytes(lines[-1]) if lines else first_hash
    return first_hash, last_hash


def read_raw_line_at_offset(source_file: str, source_offset: int) -> Optional[str]:
    """Read the original raw log line by byte offset for source traceability (PRD Section 3.4)."""
    path = Path(source_file)
    if not path.is_file():
        return None
    try:
        size = path.stat().st_size
        if source_offset < 0 or source_offset >= size:
            return None
        with open(path, "rb") as fh:
            fh.seek(source_offset)
            raw = fh.readline()
        return raw.decode("utf-8", errors="replace").rstrip("\r\n")
    except OSError:
        return None


@dataclass
class ParseContext:
    source_file: str
    session_id: str
    generation: int
    parser_state: Dict[str, Any] = field(default_factory=dict)
    session_title: str = ""
    session_workspace: str = ""
    session_model: str = ""
    started_at: str = ""
    updated_at: str = ""


class BaseLogAdapter(ABC):
    """Shared local-file incremental ingestion base class (F1.6).

    Subclasses ONLY implement format discovery, capability_profile, session_id derivation,
    and single-record parsing (parse_record). All incremental offset, dedup, reset/truncation
    detection, half-line vs dirty-line handling, and atomic commits live here.
    """

    adapter_type: str = "local_base"

    def __init__(self, storage: TraceStorage) -> None:
        self.storage = storage

    @abstractmethod
    def discover_files(self) -> List[Path]:
        """Return local log files managed by this adapter."""

    @abstractmethod
    def session_id_for_file(self, path: Path) -> str:
        """Derive a stable session_id for a given local log file."""

    @abstractmethod
    def capability_profile(self) -> Dict[str, Any]:
        """Declare field-level confidence and normalization capabilities (F2.5 / Section 3.3)."""

    @abstractmethod
    def parse_record(
        self,
        record: Dict[str, Any],
        ctx: ParseContext,
        source_offset: int,
        line_number: int,
    ) -> Tuple[List[TurnRecord], List[SpanRecord]]:
        """Parse ONE decoded JSONL record into TurnRecord(s) and SpanRecord(s)."""

    def hydrate_span(self, span: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Optional hook to lazy-load full content for truncated spans."""
        return None

    def scan_all(self, simulate_failure_after_spans: bool = False) -> Dict[str, Any]:
        """Scan all discovered files incrementally and detect deleted/missing tracked files."""
        files = self.discover_files()
        seen_paths = {str(p.resolve()) for p in files if p.exists()}

        # Detect disappeared source files -> mark existing evidence stale (PRD Section 7)
        stale_marked = 0
        for cursor in self.storage.list_cursors(adapter_type=self.adapter_type):
            if cursor.source_file not in seen_paths and not Path(cursor.source_file).exists():
                stale_marked += self.storage.mark_source_stale(
                    cursor.source_file,
                    reason="原始日志文件已从磁盘移除或路径不可访问",
                    adapter_type=self.adapter_type,
                )

        summary = {
            "adapter": self.adapter_type,
            "files_discovered": len(files),
            "files_scanned": 0,
            "files_skipped_unchanged": 0,
            "files_reset": 0,
            "inserted_spans": 0,
            "errors_logged": 0,
            "stale_spans_marked": stale_marked,
        }

        for path in files:
            res = self.scan_file(path, simulate_failure_after_spans=simulate_failure_after_spans)
            if res["skipped"]:
                summary["files_skipped_unchanged"] += 1
            else:
                summary["files_scanned"] += 1
                summary["inserted_spans"] += res["inserted_spans"]
                summary["errors_logged"] += res["errors_logged"]
                if res["reset"]:
                    summary["files_reset"] += 1

        return summary

    def scan_file(
        self,
        path: Path,
        simulate_failure_after_spans: bool = False,
    ) -> Dict[str, Any]:
        """Incrementally ingest a single JSONL log file following all 6 F1.6 boundary rules."""
        resolved = path.resolve()
        source_file = str(resolved)
        if not resolved.is_file():
            self.storage.mark_source_stale(
                source_file,
                reason="扫描时目标文件不存在",
                adapter_type=self.adapter_type,
            )
            return {"skipped": True, "reset": False, "inserted_spans": 0, "errors_logged": 0}

        st = resolved.stat()
        inode = getattr(st, "st_ino", 0)
        ctime_ns = getattr(st, "st_ctime_ns", 0)
        mtime_ns = getattr(st, "st_mtime_ns", 0)
        file_size = st.st_size
        first_hash, last_hash = _read_first_and_last_line_hashes(resolved, file_size)

        cursor = self.storage.get_cursor(source_file)
        session_id = cursor.session_id if cursor else self.session_id_for_file(resolved)

        mark_existing_stale = False
        stale_reason = ""
        parser_state: Dict[str, Any] = {}
        byte_offset = 0
        line_number = 0
        generation = 0

        if cursor is not None:
            parser_state = cursor.parser_state()
            generation = int(parser_state.get("generation", 0))

            # F1.6 #2: Truncation / shrink detection
            if file_size < cursor.byte_offset:
                mark_existing_stale = True
                stale_reason = (
                    f"检测到日志文件截断或清空（历史偏移 {cursor.byte_offset} > 当前大小 {file_size}），已从头重新扫描"
                )
                generation += 1
                parser_state = {"generation": generation}
                byte_offset = 0
                line_number = 0
            # F1.6 #1: File recreation / replacement detection (inode OR first-line hash change)
            elif (
                (cursor.inode and inode and inode != cursor.inode)
                or (cursor.first_line_hash and first_hash and first_hash != cursor.first_line_hash)
            ):
                mark_existing_stale = True
                stale_reason = "检测到日志文件被重建或首行内容变更（inode/首行摘要变化），已标记旧证据并从头重新扫描"
                generation += 1
                parser_state = {"generation": generation}
                byte_offset = 0
                line_number = 0
            else:
                byte_offset = cursor.byte_offset
                line_number = cursor.line_number
                # F1.6 #6: Joint check (do NOT rely solely on mtime)
                if (
                    byte_offset == file_size
                    and file_size == cursor.file_size
                    and first_hash == cursor.first_line_hash
                    and last_hash == cursor.last_line_hash
                ):
                    return {"skipped": True, "reset": False, "inserted_spans": 0, "errors_logged": 0}
                # Same size, offset at EOF, but last_line_hash changed => in-place modification
                if byte_offset == file_size and last_hash != cursor.last_line_hash:
                    mark_existing_stale = True
                    stale_reason = "检测到日志文件末尾内容被原地改写（末行摘要变化），已标记旧证据并重新扫描"
                    generation += 1
                    parser_state = {"generation": generation}
                    byte_offset = 0
                    line_number = 0

        ctx = ParseContext(
            source_file=source_file,
            session_id=session_id,
            generation=generation,
            parser_state=parser_state,
        )
        turns_batch: Dict[str, TurnRecord] = {}
        spans_batch: List[SpanRecord] = []
        errors_batch: List[ScanError] = []

        new_offset = byte_offset
        new_line_number = line_number

        with open(resolved, "rb") as fh:
            fh.seek(byte_offset)
            while True:
                line_start = fh.tell()
                raw_line = fh.readline()
                if not raw_line:
                    break
                has_newline = raw_line.endswith(b"\n")
                stripped = raw_line.strip()
                if not stripped:
                    # Empty line: advance only if terminated by newline
                    if has_newline:
                        new_offset = fh.tell()
                        new_line_number += 1
                        continue
                    break

                try:
                    decoded = stripped.decode("utf-8")
                    record = json.loads(decoded)
                    if not isinstance(record, dict):
                        raise ValueError("JSON line root is not an object")
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    if not has_newline:
                        # F1.6 #3a: EOF incomplete half-line still being written -> retry next poll
                        break
                    # F1.6 #3b: Completed malformed/dirty line -> log error, skip & advance offset
                    errors_batch.append(
                        ScanError(
                            source_file=source_file,
                            adapter_type=self.adapter_type,
                            byte_offset=line_start,
                            line_number=new_line_number,
                            error_type="malformed_jsonl_line",
                            message=f"第 {new_line_number} 行（offset={line_start}）JSON 解析失败，已跳过避免阻塞：{exc}",
                            created_at=_utc_now_iso(),
                        )
                    )
                    new_offset = fh.tell()
                    new_line_number += 1
                    continue

                try:
                    rec_turns, rec_spans = self.parse_record(
                        record,
                        ctx=ctx,
                        source_offset=line_start,
                        line_number=new_line_number,
                    )
                    for t in rec_turns:
                        turns_batch[t.turn_id] = t
                    spans_batch.extend(rec_spans)
                except Exception as exc:
                    errors_batch.append(
                        ScanError(
                            source_file=source_file,
                            adapter_type=self.adapter_type,
                            byte_offset=line_start,
                            line_number=new_line_number,
                            error_type="record_parse_error",
                            message=f"第 {new_line_number} 行结构解析异常，已跳过：{exc}",
                            created_at=_utc_now_iso(),
                        )
                    )

                new_offset = fh.tell()
                new_line_number += 1

        # If nothing changed (e.g. only an incomplete EOF half-line was encountered)
        if (
            not mark_existing_stale
            and not turns_batch
            and not spans_batch
            and not errors_batch
            and cursor is not None
            and new_offset == cursor.byte_offset
        ):
            return {"skipped": True, "reset": False, "inserted_spans": 0, "errors_logged": 0}

        ctx.parser_state["generation"] = generation
        new_cursor = FileCursor(
            source_file=source_file,
            adapter_type=self.adapter_type,
            session_id=session_id,
            inode=inode,
            ctime_ns=ctime_ns,
            mtime_ns=mtime_ns,
            file_size=file_size,
            byte_offset=new_offset,
            line_number=new_line_number,
            first_line_hash=first_hash,
            last_line_hash=last_hash,
            updated_at=_utc_now_iso(),
            parser_state_json=json.dumps(ctx.parser_state, ensure_ascii=False),
        )

        session_rec: Optional[SessionRecord] = None
        if turns_batch or spans_batch or mark_existing_stale:
            session_rec = SessionRecord(
                session_id=session_id,
                source_type=self.adapter_type,
                title=ctx.session_title,
                workspace=ctx.session_workspace,
                model=ctx.session_model,
                started_at=ctx.started_at,
                updated_at=ctx.updated_at or _utc_now_iso(),
                capability_profile=self.capability_profile(),
                source_file=source_file,
                evidence_status=EvidenceStatus.VALID,
            )

        commit_res = self.storage.commit_file_batch(
            session=session_rec,
            turns=list(turns_batch.values()),
            spans=spans_batch,
            cursor=new_cursor,
            errors=errors_batch,
            mark_existing_stale=mark_existing_stale,
            stale_reason=stale_reason,
            simulate_failure_after_spans=simulate_failure_after_spans,
        )
        return {
            "skipped": False,
            "reset": mark_existing_stale,
            "inserted_spans": commit_res["inserted_spans"],
            "errors_logged": commit_res["errors_logged"],
        }
