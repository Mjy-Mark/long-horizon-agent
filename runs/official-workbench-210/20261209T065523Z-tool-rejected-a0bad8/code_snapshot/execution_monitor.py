"""Side-effect checks for the single email action allowed by Improved 1."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from planning_memory import TaskMemory


def make_send_fingerprint(
    event_id: str,
    recipient: str,
    subject: str,
    body: str,
) -> str:
    """Return a stable fingerprint for one event-specific email."""

    payload = json.dumps(
        {
            "event_id": str(event_id),
            "recipient": recipient.strip().lower(),
            "subject": subject,
            "body": body,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class MonitorViolation(RuntimeError):
    """Raised when a side-effecting action fails a pre-send check."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class MonitorDecision:
    allowed: bool
    reason: str
    fingerprint: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "fingerprint": self.fingerprint,
        }


class ExecutionMonitor:
    """Allow one validated send and at most one confirmed-absent retry.

    Fingerprints are reserved before the underlying send function runs.  This
    keeps a second call from being accepted after a transport exception.  A
    retry is only available after external reconciliation authorizes it.
    """

    def __init__(self, existing_fingerprints: Iterable[str] = ()) -> None:
        self._fingerprints = set(existing_fingerprints)
        self._reserved_fingerprints: set[str] = set()
        self._send_count = 0
        self._retry_used = False
        self.checks: list[dict[str, Any]] = []

    @property
    def send_count(self) -> int:
        return self._send_count

    def _record(self, decision: MonitorDecision) -> MonitorDecision:
        self.checks.append(decision.as_dict())
        return decision

    def _block(self, reason: str, fingerprint: str | None = None) -> MonitorDecision:
        return self._record(MonitorDecision(False, reason, fingerprint))

    def check_send(
        self,
        memory: TaskMemory,
        recipient: str,
        subject: str,
        body: str,
    ) -> MonitorDecision:
        """Validate and reserve one email send.

        A failed check never calls the supplied send function.  A successful
        check reserves its fingerprint immediately and increments the send
        count before the side effect starts.
        """

        target_event = memory.target_event
        if target_event is None:
            decision = self._block("target_event_missing")
            raise MonitorViolation(decision.reason)
        if memory.prepared_email is None:
            decision = self._block("email_not_prepared")
            raise MonitorViolation(decision.reason)
        if memory.send_confirmed:
            decision = self._block("send_already_confirmed")
            raise MonitorViolation(decision.reason)

        retry = memory.send_attempted
        if retry:
            if self._retry_used:
                decision = self._block("retry_already_used")
                raise MonitorViolation(decision.reason)
            # Preserve the original single-send guard for a send that has not
            # yet gone through the reconciliation state transition.
            if memory.side_effect_status == "not_started":
                decision = self._block("send_already_attempted")
                raise MonitorViolation(decision.reason)
            if memory.side_effect_status != "confirmed_absent":
                decision = self._block("retry_side_effect_not_absent")
                raise MonitorViolation(decision.reason)
            if not memory.retry_authorized:
                decision = self._block("retry_not_authorized")
                raise MonitorViolation(decision.reason)
        elif memory.side_effect_status != "not_started":
            decision = self._block("retry_side_effect_not_absent")
            raise MonitorViolation(decision.reason)

        fingerprint = make_send_fingerprint(
            target_event["event_id"], recipient, subject, body
        )
        prepared = memory.prepared_email
        if recipient.strip().lower() != prepared["recipient"].strip().lower():
            decision = self._block("recipient_mismatch", fingerprint)
            raise MonitorViolation(decision.reason)
        if subject != prepared["subject"]:
            decision = self._block("subject_mismatch", fingerprint)
            raise MonitorViolation(decision.reason)
        if body != prepared["body"]:
            decision = self._block("body_mismatch", fingerprint)
            raise MonitorViolation(decision.reason)
        if not retry and self._send_count >= 1:
            decision = self._block("multiple_send_attempts", fingerprint)
            raise MonitorViolation(decision.reason)
        if fingerprint in self._fingerprints:
            decision = self._block("duplicate_send_fingerprint", fingerprint)
            raise MonitorViolation(decision.reason)
        if not retry and fingerprint in self._reserved_fingerprints:
            decision = self._block("duplicate_send_fingerprint", fingerprint)
            raise MonitorViolation(decision.reason)

        self._reserved_fingerprints.add(fingerprint)
        self._send_count += 1
        if retry:
            self._retry_used = True
        return self._record(MonitorDecision(True, "allowed", fingerprint))

    def guarded_send_email(
        self,
        memory: TaskMemory,
        send_fn: Callable[[str, str, str], Any],
        recipient: str,
        subject: str,
        body: str,
    ) -> Any:
        """Run the pre-send check, mark the attempt, and invoke ``send_fn``."""

        retry = memory.send_attempted
        self.check_send(memory, recipient, subject, body)
        if retry:
            memory.mark_retry_attempted()
        else:
            memory.mark_send_attempted()
        return send_fn(recipient, subject, body)

    def snapshot(self) -> dict[str, Any]:
        return {
            "send_count": self._send_count,
            "retry_used": self._retry_used,
            "checks": list(self.checks),
            "reserved_fingerprints": sorted(self._reserved_fingerprints),
            "known_fingerprints": sorted(self._fingerprints),
        }
