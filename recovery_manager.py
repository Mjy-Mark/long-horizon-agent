"""Offline helpers for reconciling the state of a send operation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable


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
