"""Audit log — append-only JSONL for all self-modification events."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import structlog

from ignition.autonomy.models import ModificationRequest, ModificationResult

log = structlog.get_logger()

_DEFAULT_AUDIT_PATH = Path("data/autonomy_audit.jsonl")


class AuditLog:
    """Append-only audit log for self-modification events."""

    def __init__(self, path: Path = _DEFAULT_AUDIT_PATH) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, entry: dict) -> None:
        entry["timestamp"] = datetime.now(timezone.utc).isoformat()
        try:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            log.error("audit.write_failed", error=str(e))

    def log_rejection(self, request: ModificationRequest, reason: str) -> None:
        """Log a rejected modification request."""
        self._append({
            "event": "rejection",
            "request_id": request.id,
            "tier": request.tier,
            "request": request.model_dump(mode="json"),
            "reason": reason,
        })
        log.info(
            "audit.rejection",
            request_id=request.id,
            tier=request.tier,
            reason=reason,
        )

    def log_application(
        self, request: ModificationRequest, result: ModificationResult
    ) -> None:
        """Log an applied modification (success or failure)."""
        self._append({
            "event": "application",
            "request_id": request.id,
            "tier": request.tier,
            "success": result.success,
            "request": request.model_dump(mode="json"),
            "result": result.model_dump(mode="json"),
            "rollback_data": result.rollback_data,
        })
        log.info(
            "audit.application",
            request_id=request.id,
            tier=request.tier,
            success=result.success,
            message=result.message,
        )
