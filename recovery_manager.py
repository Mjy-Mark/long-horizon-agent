"""Offline helpers for reconciling the state of a send operation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Iterable

from planning_memory import TaskMemory


@dataclass(frozen=True)
class RecoveryDecision:
    """A side-effect recovery decision that does not execute any action."""

    recoverable: bool
    failure_type: str
    allowed_actions: list[str]
    requires_reconciliation: bool
    retry_authorized: bool
    reason: str


class StateReconciler:
    """Compare mailbox snapshots and classify the observed send outcome."""

    @staticmethod
    def _email_value(row: dict[str, Any], field: str) -> Any:
        if field == "recipient":
            # WorkBench stores this value as ``sender/recipient`` while the
            # small reconciliation contract uses the clearer ``recipient``.
            return row.get("recipient", row.get("sender/recipient"))
        return row.get(field)

    @classmethod
    def _matches_expected(
        cls, row: dict[str, Any], expected_email: dict[str, str]
    ) -> bool:
        recipient = cls._email_value(row, "recipient")
        expected_recipient = expected_email["recipient"]
        return (
            isinstance(recipient, str)
            and recipient.strip().lower() == expected_recipient.strip().lower()
            and cls._email_value(row, "subject") == expected_email["subject"]
            and cls._email_value(row, "body") == expected_email["body"]
        )

    @staticmethod
    def _new_rows(
        initial_rows: list[dict[str, Any]], current_rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Return rows present in ``current_rows`` but absent from the initial snapshot."""

        initial_ids = [row.get("email_id") for row in initial_rows]
        current_ids = [row.get("email_id") for row in current_rows]
        has_complete_ids = all(value is not None for value in initial_ids + current_ids)

        if has_complete_ids:
            initial_id_set = set(initial_ids)
            return [row for row in current_rows if row.get("email_id") not in initial_id_set]

        # Some lightweight test fixtures omit IDs.  Treat rows as a multiset so
        # an unchanged row is consumed once and a repeated row is observable.
        remaining = [deepcopy(row) for row in initial_rows]
        added_rows: list[dict[str, Any]] = []
        for row in current_rows:
            try:
                remaining.remove(row)
            except ValueError:
                added_rows.append(row)
        return added_rows

    def reconcile_send_state(
        self,
        initial_emails: Iterable[dict[str, Any]],
        current_emails: Iterable[dict[str, Any]],
        expected_email: dict[str, str],
    ) -> dict[str, Any]:
        """Classify the mailbox delta for one expected email send.

        The returned ``status`` is one of ``confirmed_present``,
        ``confirmed_absent``, ``duplicate_present`` or ``unexpected_present``.
        Only rows newly present in the current snapshot are considered; older
        matching messages do not make a new send look confirmed.
        """

        initial_rows = [deepcopy(row) for row in initial_emails]
        current_rows = [deepcopy(row) for row in current_emails]
        if not isinstance(expected_email, dict):
            raise ValueError("expected_email 必须是对象")

        required_fields = {"recipient", "subject", "body"}
        missing_fields = required_fields - set(expected_email)
        if missing_fields:
            raise ValueError(f"expected_email 缺少字段: {sorted(missing_fields)}")

        new_rows = self._new_rows(initial_rows, current_rows)
        matching_rows = [
            row for row in new_rows if self._matches_expected(row, expected_email)
        ]
        unexpected_rows = [
            row for row in new_rows if not self._matches_expected(row, expected_email)
        ]

        if not new_rows:
            status = "confirmed_absent"
        elif unexpected_rows:
            status = "unexpected_present"
        elif len(matching_rows) > 1:
            status = "duplicate_present"
        else:
            status = "confirmed_present"

        return {
            "status": status,
            "expected_email": deepcopy(expected_email),
            "initial_count": len(initial_rows),
            "current_count": len(current_rows),
            "added_emails": deepcopy(new_rows),
            "matching_emails": deepcopy(matching_rows),
            "unexpected_emails": deepcopy(unexpected_rows),
            "matching_count": len(matching_rows),
            "unexpected_count": len(unexpected_rows),
            "duplicate_count": max(0, len(matching_rows) - 1),
            "side_effect_detected": bool(new_rows),
        }


class RecoveryManager:
    """Classify send failures and apply offline reconciliation results.

    This manager only updates ``TaskMemory``.  It deliberately does not call
    an email tool or authorize an actual retry operation; that integration is
    reserved for the later ExecutionMonitor step.
    """

    _RECONCILIATION_STATUSES = {
        "confirmed_present",
        "confirmed_absent",
        "duplicate_present",
        "unexpected_present",
    }

    def classify_send_failure(self, error: dict[str, Any]) -> RecoveryDecision:
        """Classify a send error without changing task state."""

        if not isinstance(error, dict):
            return RecoveryDecision(
                recoverable=False,
                failure_type="invalid_error",
                allowed_actions=[],
                requires_reconciliation=False,
                retry_authorized=False,
                reason="发送错误格式无效，安全终止",
            )

        code = error.get("code")
        failure_type = code if isinstance(code, str) and code.strip() else "unknown_error"
        if failure_type == "send_outcome_unknown":
            return RecoveryDecision(
                recoverable=True,
                failure_type="send_outcome_unknown",
                allowed_actions=["reconcile_send_state"],
                requires_reconciliation=True,
                retry_authorized=False,
                reason="发送结果未知，必须先查询环境状态",
            )

        return RecoveryDecision(
            recoverable=False,
            failure_type=failure_type,
            allowed_actions=[],
            requires_reconciliation=False,
            retry_authorized=False,
            reason="发送失败类型不支持自动恢复，安全终止",
        )

    @staticmethod
    def _result_details(result: dict[str, Any]) -> dict[str, Any]:
        return deepcopy(result)

    def apply_reconciliation(
        self,
        memory: TaskMemory,
        result: dict[str, Any],
    ) -> RecoveryDecision:
        """Apply a StateReconciler result to ``memory``."""

        if not isinstance(memory, TaskMemory):
            raise TypeError("memory 必须是 TaskMemory")
        if not isinstance(result, dict):
            return self.handle_reconciliation_failure(
                memory, {"code": "invalid_reconciliation_result", "result": result}
            )

        status = result.get("status")
        if status not in self._RECONCILIATION_STATUSES:
            return self.handle_reconciliation_failure(
                memory,
                {
                    "code": "invalid_reconciliation_status",
                    "status": status,
                    "result": result,
                },
            )

        if status == "confirmed_present":
            memory.side_effect_status = "confirmed_present"
            memory.retry_authorized = False
            memory.mark_send_confirmed(self._result_details(result))
            decision = RecoveryDecision(
                recoverable=False,
                failure_type="confirmed_present",
                allowed_actions=[],
                requires_reconciliation=False,
                retry_authorized=False,
                reason="发送已确认，结束任务",
            )
        elif status == "confirmed_absent":
            memory.side_effect_status = "confirmed_absent"
            memory.retry_authorized = True
            decision = RecoveryDecision(
                recoverable=True,
                failure_type="confirmed_absent",
                allowed_actions=["retry_send"],
                requires_reconciliation=False,
                retry_authorized=True,
                reason="未发现发送副作用，可以授权一次重试",
            )
        elif status == "duplicate_present":
            memory.side_effect_status = "duplicate_present"
            memory.retry_authorized = False
            memory.mark_failed(self._result_details(result))
            decision = RecoveryDecision(
                recoverable=False,
                failure_type="duplicate_present",
                allowed_actions=[],
                requires_reconciliation=False,
                retry_authorized=False,
                reason="检测到重复发送，安全终止",
            )
        else:  # status == "unexpected_present"
            memory.side_effect_status = "unexpected_present"
            memory.retry_authorized = False
            memory.mark_failed(self._result_details(result))
            decision = RecoveryDecision(
                recoverable=False,
                failure_type="unexpected_present",
                allowed_actions=[],
                requires_reconciliation=False,
                retry_authorized=False,
                reason="检测到意外副作用，安全终止",
            )

        memory.record_recovery("apply_reconciliation", self._result_details(result))
        return decision

    def handle_reconciliation_failure(
        self,
        memory: TaskMemory,
        error: Any,
    ) -> RecoveryDecision:
        """Keep the send outcome unknown when reconciliation itself fails."""

        if not isinstance(memory, TaskMemory):
            raise TypeError("memory 必须是 TaskMemory")

        details = deepcopy(error)
        memory.status = "uncertain"
        memory.side_effect_status = "unknown"
        memory.last_failure = deepcopy(details)
        memory.last_observation = deepcopy(details)
        memory.retry_authorized = False
        memory.record_recovery(
            "reconcile_send_state",
            {"code": "reconciliation_failed", "error": details},
        )

        return RecoveryDecision(
            recoverable=False,
            failure_type="reconciliation_failed",
            allowed_actions=[],
            requires_reconciliation=True,
            retry_authorized=False,
            reason="发送状态对账失败，保持不确定状态",
        )
