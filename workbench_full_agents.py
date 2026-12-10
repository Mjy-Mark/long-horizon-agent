"""Generalized multi-domain WorkBench agents (Baseline, Improved 1, Improved 2 v2).

This module adapts the Planner-Guided ReAct, Side-Effect ExecutionMonitor,
StateReconciler, and RecoveryManager architecture to the full 27-tool,
5-domain official WorkBench runtime (`third_party/WorkBench-local-qwen`).

It does not modify the frozen single-template subset controllers or tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
WORKBENCH_REPO = PROJECT_ROOT / "third_party" / "WorkBench-local-qwen"


def ensure_workbench_on_path() -> Path:
    if str(WORKBENCH_REPO) not in sys.path:
        sys.path.insert(0, str(WORKBENCH_REPO))
    return WORKBENCH_REPO


# Mapping from each of the 14 official WorkBench side-effect tools to the
# mutated ToolState DataFrame attribute and mutation kind.
SIDE_EFFECT_TOOL_SPECS: dict[str, dict[str, str]] = {
    "calendar.create_event": {"table": "calendar_events", "id_col": "event_id", "kind": "add"},
    "calendar.delete_event": {"table": "calendar_events", "id_col": "event_id", "kind": "delete"},
    "calendar.update_event": {"table": "calendar_events", "id_col": "event_id", "kind": "update"},
    "email.send_email": {"table": "emails", "id_col": "email_id", "kind": "add"},
    "email.delete_email": {"table": "emails", "id_col": "email_id", "kind": "delete"},
    "email.forward_email": {"table": "emails", "id_col": "email_id", "kind": "add"},
    "email.reply_email": {"table": "emails", "id_col": "email_id", "kind": "add"},
    "analytics.create_plot": {"table": "plots_data", "id_col": "file_path", "kind": "add"},
    "project_management.create_task": {"table": "project_tasks", "id_col": "task_id", "kind": "add"},
    "project_management.delete_task": {"table": "project_tasks", "id_col": "task_id", "kind": "delete"},
    "project_management.update_task": {"table": "project_tasks", "id_col": "task_id", "kind": "update"},
    "customer_relationship_manager.add_customer": {"table": "crm_data", "id_col": "customer_id", "kind": "add"},
    "customer_relationship_manager.delete_customer": {"table": "crm_data", "id_col": "customer_id", "kind": "delete"},
    "customer_relationship_manager.update_customer": {"table": "crm_data", "id_col": "customer_id", "kind": "update"},
}

MUTABLE_TABLES: tuple[tuple[str, str], ...] = (
    ("calendar_events", "event_id"),
    ("emails", "email_id"),
    ("project_tasks", "task_id"),
    ("crm_data", "customer_id"),
    ("plots_data", "file_path"),
)

REQUIRED_NON_EMPTY_ARGS: dict[str, tuple[str, ...]] = {
    "email.send_email": ("recipient", "subject", "body"),
    "email.delete_email": ("email_id",),
    "email.forward_email": ("email_id", "recipient"),
    "email.reply_email": ("email_id", "body"),
    "calendar.create_event": ("event_name", "participant_email", "event_start", "duration"),
    "calendar.delete_event": ("event_id",),
    "calendar.update_event": ("event_id", "field", "new_value"),
    "project_management.create_task": ("task_name", "assigned_to_email", "list_name", "due_date", "board"),
    "project_management.delete_task": ("task_id",),
    "project_management.update_task": ("task_id", "field", "new_value"),
    "customer_relationship_manager.add_customer": ("customer_name",),
    "customer_relationship_manager.delete_customer": ("customer_id",),
    "customer_relationship_manager.update_customer": ("customer_id", "field", "new_value"),
}

DOMAIN_ALIASES: dict[str, str] = {
    "crm": "customer_relationship_manager",
}

GENERAL_PLAN_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "WorkBenchGeneralPlan",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "goal": {"type": "string"},
                "read_steps": {"type": "array", "items": {"type": "string"}},
                "condition_to_check": {"type": "string"},
                "expected_write_tools": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "goal",
                "read_steps",
                "condition_to_check",
                "expected_write_tools",
            ],
        },
    },
}

DYNAMIC_SUBGOAL_PLAN_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "WorkBenchDynamicSubgoalPlan",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "goal": {"type": "string"},
                "is_conditional": {"type": "boolean"},
                "condition_expression": {"type": "string"},
                "subgoals": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "id": {"type": "string"},
                            "kind": {"type": "string", "enum": ["read", "write"]},
                            "tool_hint": {"type": "string"},
                            "description": {"type": "string"},
                            "depends_on": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["id", "kind", "tool_hint", "description", "depends_on"],
                    },
                },
            },
            "required": ["goal", "is_conditional", "condition_expression", "subgoals"],
        },
    },
}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_ENTITY_ID_RE = re.compile(r"\b\d{8}\b")
_GROUNDED_EMAIL_FIELDS: dict[str, tuple[str, ...]] = {
    "email.send_email": ("recipient",),
    "email.forward_email": ("recipient",),
    "calendar.create_event": ("participant_email",),
    "project_management.create_task": ("assigned_to_email",),
    "customer_relationship_manager.add_customer": ("assigned_to_email",),
}
_GROUNDED_READ_EMAIL_FIELDS: dict[str, tuple[str, ...]] = {
    "project_management.search_tasks": ("assigned_to_email",),
    "customer_relationship_manager.search_customers": ("assigned_to_email",),
}
_FREE_SLOT_TASK_RE = re.compile(
    r"\b(free|available|earliest time|first time)\b", flags=re.IGNORECASE
)
_GROUNDED_ID_FIELDS: dict[str, str] = {
    "calendar.delete_event": "event_id",
    "calendar.update_event": "event_id",
    "email.delete_email": "email_id",
    "email.forward_email": "email_id",
    "email.reply_email": "email_id",
    "project_management.delete_task": "task_id",
    "project_management.update_task": "task_id",
    "customer_relationship_manager.delete_customer": "customer_id",
    "customer_relationship_manager.update_customer": "customer_id",
}
_APP_REJECTION_PATTERNS = (
    "not valid",
    "invalid ",
    "not found",
    "not provided",
    "does not exist",
    "no customer found",
    "no event found",
    "no email found",
    "no task found",
    "missing task details",
    "please provide all required fields",
    "must be one of ",
)


class VerifiedFactStore:
    """Tracks grounded entities, read domains, and calendar checks from observations."""

    def __init__(self, task_text: str = "") -> None:
        self.verified_emails: set[str] = set()
        self.verified_ids: set[str] = set()
        self.domains_read: set[str] = set()
        self.read_tools_called: list[str] = []
        self.calendar_full_day_dates_checked: set[str] = set()
        self.seed_from_text(task_text)

    def seed_from_text(self, text: str) -> None:
        if not text:
            return
        for email in _EMAIL_RE.findall(text):
            self.verified_emails.add(email.lower())
        for eid in _ENTITY_ID_RE.findall(text):
            self.verified_ids.add(eid)

    def _record_calendar_check(self, arguments: dict[str, Any] | None) -> None:
        if arguments is None:
            # Legacy two-argument callers cannot supply a coverage range.
            self.calendar_full_day_dates_checked.add("*")
            return
        if str(arguments.get("query", "") or "").strip():
            return
        try:
            start = datetime.fromisoformat(str(arguments.get("time_min", "") or "").strip())
            end = datetime.fromisoformat(str(arguments.get("time_max", "") or "").strip())
            # WorkBench uses local naive timestamps. Incomplete or invalid ranges
            # must not authorize bookings on unrelated dates.
            if start.tzinfo is not None or end.tzinfo is not None or end < start:
                return
            if (end.date() - start.date()).days > 31:
                return
        except ValueError:
            return
        for offset in range((end.date() - start.date()).days + 1):
            day = start.date() + timedelta(days=offset)
            day_start = datetime.combine(day, datetime.min.time())
            day_end = day_start.replace(hour=23, minute=59, second=59)
            if start <= day_start and end >= day_end:
                self.calendar_full_day_dates_checked.add(day.isoformat())

    def has_checked_calendar_date(self, target_date: str) -> bool:
        if "*" in self.calendar_full_day_dates_checked:
            return True
        try:
            day = date.fromisoformat(target_date[:10]).isoformat()
        except ValueError:
            return False
        return day in self.calendar_full_day_dates_checked

    def ingest_read_observation(
        self,
        tool_name: str,
        observation: str,
        arguments: dict[str, Any] | None = None,
    ) -> None:
        self.read_tools_called.append(tool_name)
        lowered = observation.lower()
        is_error = observation.startswith("Error calling ") or any(
            pat in lowered for pat in ("not valid", "invalid ", "not provided")
        )
        if not is_error:
            self.domains_read.add(tool_name.split(".")[0])
            if tool_name == "calendar.search_events":
                self._record_calendar_check(arguments)
            self.seed_from_text(observation)

    def ingest_write_observation(self, observation: str) -> None:
        self.seed_from_text(observation)

    def summary(self) -> dict[str, Any]:
        return {
            "domains_read": sorted(self.domains_read),
            "verified_emails": sorted(self.verified_emails)[:12],
            "verified_ids_count": len(self.verified_ids),
            "calendar_full_day_dates_checked": sorted(self.calendar_full_day_dates_checked)[:12],
        }


class SubgoalStateTracker:
    """Maintains dynamic subgoal progress and condition-aware completion checks."""

    def __init__(self, plan: dict[str, Any], task: str, available_write_tools: set[str]) -> None:
        self.goal: str = str(plan.get("goal", task))
        self.is_conditional: bool = bool(plan.get("is_conditional", False))
        self.condition_expression: str = str(plan.get("condition_expression", "none"))
        self.has_otherwise_branch: bool = bool(
            re.search(r"\b(otherwise|or else)\b", task, flags=re.IGNORECASE)
        )
        self.available_write_tools = set(available_write_tools)
        self.subgoals: list[dict[str, Any]] = []
        for idx, sg in enumerate(plan.get("subgoals", []), 1):
            if not isinstance(sg, dict):
                continue
            self.subgoals.append(
                {
                    "id": str(sg.get("id") or f"sg_{idx}"),
                    "kind": str(sg.get("kind", "read")),
                    "tool_hint": str(sg.get("tool_hint", "")),
                    "description": str(sg.get("description", "")),
                    "depends_on": list(sg.get("depends_on", [])),
                    "status": "pending",
                }
            )
        self.successful_writes: list[str] = []
        self.crm_search_hit_cap: bool = False
        self.crm_deletes_since_search: int = 0
        self.completion_nudges: int = 0
        self.max_completion_nudges: int = 2

    def record_read(self, tool_name: str, observation: str) -> None:
        domain = tool_name.split(".")[0]
        for sg in self.subgoals:
            if sg["kind"] == "read" and sg["status"] == "pending":
                hint = sg["tool_hint"]
                if hint == tool_name or (hint and hint.split(".")[0] == domain):
                    sg["status"] = "completed"
        if tool_name == "customer_relationship_manager.search_customers":
            id_hits = len(_ENTITY_ID_RE.findall(observation))
            self.crm_search_hit_cap = id_hits >= 5
            self.crm_deletes_since_search = 0

    def record_write(self, tool_name: str, *, succeeded: bool, rejected: bool) -> None:
        if not succeeded or rejected:
            return
        self.successful_writes.append(tool_name)
        matched = False
        for sg in self.subgoals:
            if sg["kind"] == "write" and sg["status"] == "pending":
                if sg["tool_hint"] == tool_name:
                    if not matched:
                        sg["status"] = "completed"
                        matched = True
                    elif self.has_otherwise_branch:
                        # Avoid prompting the model to execute both sides of an if/otherwise branch.
                        sg["status"] = "skipped_alternative_branch"
        if tool_name == "customer_relationship_manager.delete_customer":
            self.crm_deletes_since_search += 1

    def progress_line(self, fact_store: VerifiedFactStore) -> str:
        done = [sg["id"] for sg in self.subgoals if sg["status"] == "completed"]
        pending = [
            f"{sg['id']}({sg['kind']}:{sg['tool_hint']})"
            for sg in self.subgoals
            if sg["status"] == "pending"
        ]
        emails = sorted(fact_store.verified_emails)[:8]
        return (
            f"[Subgoal Progress] completed={done} | pending={pending} | "
            f"verified_emails={emails} | verified_ids_count={len(fact_store.verified_ids)}"
        )

    def check_completion_gate(
        self,
        monitor: "GenericSideEffectMonitor",
        fact_store: VerifiedFactStore,
    ) -> str | None:
        """Return a continuation prompt if the agent stopped prematurely, else None."""
        if self.completion_nudges >= self.max_completion_nudges:
            return None

        # 1. Never exit silently with an unreconciled uncertain side effect.
        unreconciled = [
            p
            for p in monitor.pending_by_id.values()
            if p.status == "uncertain"
            and not any(
                h.get("status") == "reconciliation_failed"
                for h in p.reconciliation_history
            )
        ]
        if unreconciled:
            self.completion_nudges += 1
            ids = [p.action_id for p in unreconciled]
            return (
                f"Action(s) {ids} have uncertain side-effect status. "
                "You MUST call reconcile_action_state(action_id=...) before finishing."
            )

        # 2. Pagination replanning: deleted a full 5-item CRM search page without re-querying.
        if self.crm_search_hit_cap and self.crm_deletes_since_search >= 5:
            self.completion_nudges += 1
            return (
                "Your previous customer_relationship_manager.search_customers returned 5 records "
                "(the tool's per-call cap) and you deleted 5 records. Re-run "
                "customer_relationship_manager.search_customers now to check whether additional "
                "matching records still remain before finishing."
            )

        # 3. Pending write subgoal when condition was already confirmed true (or unconditional).
        executed_write_set = set(self.successful_writes)
        pending_distinct_writes = [
            sg
            for sg in self.subgoals
            if sg["kind"] == "write"
            and sg["status"] == "pending"
            and sg["tool_hint"] in self.available_write_tools
            and sg["tool_hint"] not in executed_write_set
        ]

        if self.successful_writes and pending_distinct_writes and not self.has_otherwise_branch:
            self.completion_nudges += 1
            desc = "; ".join(
                f"{sg['id']} ({sg['tool_hint']}: {sg['description']})"
                for sg in pending_distinct_writes
            )
            return (
                "You have not completed all required subgoals yet. "
                f"Remaining pending write subgoal(s): {desc}. "
                f"Verified emails so far: {sorted(fact_store.verified_emails)[:8]}. "
                "Complete the remaining required action(s) before giving your final answer."
            )

        # 4. Unconditional task that performed read(s) but zero writes yet.
        if (
            not self.is_conditional
            and not self.successful_writes
            and pending_distinct_writes
            and monitor.read_call_count >= 1
        ):
            self.completion_nudges += 1
            desc = "; ".join(
                f"{sg['id']} ({sg['tool_hint']}: {sg['description']})"
                for sg in pending_distinct_writes
            )
            return (
                "This task requires executing the planned action(s), but none have succeeded yet. "
                f"Pending write subgoal(s): {desc}. "
                f"Verified emails: {sorted(fact_store.verified_emails)[:8]}. "
                "Gather any missing verified email/ID/availability facts and execute the required action(s)."
            )

        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "is_conditional": self.is_conditional,
            "condition_expression": self.condition_expression,
            "has_otherwise_branch": self.has_otherwise_branch,
            "subgoals": deepcopy(self.subgoals),
            "successful_writes": list(self.successful_writes),
            "completion_nudges": self.completion_nudges,
        }


def make_action_fingerprint(tool_name: str, arguments: dict[str, Any]) -> str:
    """Stable SHA-256 fingerprint for one side-effecting tool invocation."""
    normalized: dict[str, str] = {}
    for key, value in arguments.items():
        text = "" if value is None else str(value).strip()
        if "email" in key.lower() or key.lower() == "recipient":
            text = text.lower()
        normalized[str(key)] = text
    payload = json.dumps(
        {"tool": tool_name, "arguments": normalized},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def snapshot_tool_state(state: Any) -> dict[str, list[dict[str, Any]]]:
    """Capture a deep row-dict snapshot of all mutable ToolState DataFrames."""
    snap: dict[str, list[dict[str, Any]]] = {}
    for table_name, _ in MUTABLE_TABLES:
        df = getattr(state, table_name, None)
        if df is None:
            snap[table_name] = []
        elif isinstance(df, pd.DataFrame):
            snap[table_name] = [
                {str(k): ("" if pd.isna(v) else str(v)) for k, v in row.items()}
                for row in df.to_dict(orient="records")
            ]
        else:
            snap[table_name] = deepcopy(list(df))
    return snap


def _diff_table_rows(
    before_rows: list[dict[str, Any]],
    after_rows: list[dict[str, Any]],
    id_col: str,
) -> dict[str, list[dict[str, Any]]]:
    before_ids = [row.get(id_col) for row in before_rows]
    after_ids = [row.get(id_col) for row in after_rows]
    has_unique_ids = (
        all(val is not None and val != "" for val in before_ids + after_ids)
        and len(before_ids) == len(set(before_ids))
        and len(after_ids) == len(set(after_ids))
    )

    if has_unique_ids:
        before_by_id = {row[id_col]: row for row in before_rows}
        after_by_id = {row[id_col]: row for row in after_rows}
        added = [after_by_id[k] for k in after_by_id if k not in before_by_id]
        deleted = [before_by_id[k] for k in before_by_id if k not in after_by_id]
        modified = [
            {"before": before_by_id[k], "after": after_by_id[k]}
            for k in before_by_id
            if k in after_by_id and before_by_id[k] != after_by_id[k]
        ]
        return {"added": added, "deleted": deleted, "modified": modified}

    # Multiset fallback for tables without unique IDs (e.g. duplicate plot paths).
    remaining = [deepcopy(row) for row in before_rows]
    added = []
    for row in after_rows:
        try:
            remaining.remove(row)
        except ValueError:
            added.append(deepcopy(row))
    return {"added": added, "deleted": remaining, "modified": []}


class GenericStateReconciler:
    """Compare pre/post ToolState snapshots and classify a side-effect outcome."""

    @staticmethod
    def _row_matches_add(tool_name: str, args: dict[str, Any], row: dict[str, Any]) -> bool:
        def _norm(val: Any) -> str:
            return "" if val is None else str(val).strip().lower()

        if tool_name == "email.send_email":
            return (
                _norm(row.get("sender/recipient")) == _norm(args.get("recipient"))
                and str(row.get("subject", "")) == str(args.get("subject", ""))
                and str(row.get("body", "")) == str(args.get("body", ""))
            )
        if tool_name == "email.forward_email":
            return _norm(row.get("sender/recipient")) == _norm(args.get("recipient"))
        if tool_name == "email.reply_email":
            return str(args.get("body", "")) in str(row.get("body", ""))
        if tool_name == "calendar.create_event":
            return (
                _norm(row.get("event_name")) == _norm(args.get("event_name"))
                and _norm(row.get("participant_email")) == _norm(args.get("participant_email"))
                and _norm(row.get("event_start")) == _norm(args.get("event_start"))
                and _norm(row.get("duration")) == _norm(args.get("duration"))
            )
        if tool_name == "project_management.create_task":
            return (
                _norm(row.get("task_name")) == _norm(args.get("task_name"))
                and _norm(row.get("assigned_to_email")) == _norm(args.get("assigned_to_email"))
                and str(row.get("list_name", "")) == str(args.get("list_name", ""))
                and _norm(row.get("due_date")) == _norm(args.get("due_date"))
                and str(row.get("board", "")) == str(args.get("board", ""))
            )
        if tool_name == "customer_relationship_manager.add_customer":
            return _norm(row.get("customer_name")) == _norm(args.get("customer_name"))
        if tool_name == "analytics.create_plot":
            return bool(row.get("file_path"))
        return True

    def reconcile_action_state(
        self,
        before_snapshot: dict[str, list[dict[str, Any]]],
        after_snapshot: dict[str, list[dict[str, Any]]],
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        spec = SIDE_EFFECT_TOOL_SPECS.get(tool_name)
        if spec is None:
            raise ValueError(f"不支持对账的非副作用工具: {tool_name}")

        target_table = spec["table"]
        id_col = spec["id_col"]
        kind = spec["kind"]

        diffs: dict[str, dict[str, list[dict[str, Any]]]] = {}
        other_table_changes: dict[str, dict[str, int]] = {}
        for table_name, table_id_col in MUTABLE_TABLES:
            diff = _diff_table_rows(
                before_snapshot.get(table_name, []),
                after_snapshot.get(table_name, []),
                table_id_col,
            )
            diffs[table_name] = diff
            if table_name != target_table and (
                diff["added"] or diff["deleted"] or diff["modified"]
            ):
                other_table_changes[table_name] = {
                    "added": len(diff["added"]),
                    "deleted": len(diff["deleted"]),
                    "modified": len(diff["modified"]),
                }

        target_diff = diffs[target_table]
        added = target_diff["added"]
        deleted = target_diff["deleted"]
        modified = target_diff["modified"]
        any_target_change = bool(added or deleted or modified)

        if not any_target_change and not other_table_changes:
            status = "confirmed_absent"
        elif other_table_changes:
            status = "unexpected_present"
        elif kind == "add":
            if deleted or modified:
                status = "unexpected_present"
            else:
                matching = [
                    row for row in added if self._row_matches_add(tool_name, arguments, row)
                ]
                unexpected = [
                    row for row in added if not self._row_matches_add(tool_name, arguments, row)
                ]
                if unexpected:
                    status = "unexpected_present"
                elif len(matching) > 1:
                    status = "duplicate_present"
                elif len(matching) == 1:
                    status = "confirmed_present"
                else:
                    status = "confirmed_absent"
        elif kind == "delete":
            expected_id = str(arguments.get(id_col, "")).strip()
            if added or modified:
                status = "unexpected_present"
            elif len(deleted) == 1 and (
                not expected_id or str(deleted[0].get(id_col, "")).strip() == expected_id
            ):
                status = "confirmed_present"
            else:
                status = "unexpected_present"
        else:  # kind == "update"
            expected_id = str(arguments.get(id_col, "")).strip()
            if added or deleted:
                status = "unexpected_present"
            elif len(modified) == 1 and (
                not expected_id
                or str(modified[0]["after"].get(id_col, "")).strip() == expected_id
            ):
                status = "confirmed_present"
            else:
                status = "unexpected_present"

        return {
            "status": status,
            "tool": tool_name,
            "target_table": target_table,
            "mutation_kind": kind,
            "arguments": deepcopy(arguments),
            "target_diff_counts": {
                "added": len(added),
                "deleted": len(deleted),
                "modified": len(modified),
            },
            "other_table_changes": other_table_changes,
            "side_effect_detected": status != "confirmed_absent",
        }


@dataclass
class PendingSideEffect:
    action_id: str
    tool_name: str
    arguments: dict[str, Any]
    fingerprint: str
    before_snapshot: dict[str, list[dict[str, Any]]]
    status: str = "attempted"  # attempted | uncertain | confirmed | rejected | failed
    side_effect_status: str = "not_started"
    retry_authorized: bool = False
    retry_used: bool = False
    attempt_count: int = 1
    reconciliation_history: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class GenericRecoveryDecision:
    recoverable: bool
    failure_type: str
    allowed_actions: list[str]
    requires_reconciliation: bool
    retry_authorized: bool
    reason: str


class GenericRecoveryManager:
    """Apply reconciliation outcomes to a PendingSideEffect record."""

    def classify_failure(self, error_code: str) -> GenericRecoveryDecision:
        if error_code == "action_outcome_unknown":
            return GenericRecoveryDecision(
                recoverable=True,
                failure_type="action_outcome_unknown",
                allowed_actions=["reconcile_action_state"],
                requires_reconciliation=True,
                retry_authorized=False,
                reason="写操作结果未知，必须先调用 reconcile_action_state 查询环境状态",
            )
        return GenericRecoveryDecision(
            recoverable=False,
            failure_type=error_code,
            allowed_actions=[],
            requires_reconciliation=False,
            retry_authorized=False,
            reason="不支持自动恢复的失败类型，安全终止",
        )

    def apply_reconciliation(
        self,
        pending: PendingSideEffect,
        reconciliation: dict[str, Any],
    ) -> GenericRecoveryDecision:
        status = reconciliation.get("status")
        pending.reconciliation_history.append(deepcopy(reconciliation))

        if status == "confirmed_present":
            pending.status = "confirmed"
            pending.side_effect_status = "confirmed_present"
            pending.retry_authorized = False
            return GenericRecoveryDecision(
                recoverable=False,
                failure_type="confirmed_present",
                allowed_actions=[],
                requires_reconciliation=False,
                retry_authorized=False,
                reason="状态变更已确认，禁止重试",
            )
        if status == "confirmed_absent":
            pending.side_effect_status = "confirmed_absent"
            if pending.retry_used:
                pending.status = "failed"
                pending.retry_authorized = False
                return GenericRecoveryDecision(
                    recoverable=False,
                    failure_type="retry_exhausted",
                    allowed_actions=[],
                    requires_reconciliation=False,
                    retry_authorized=False,
                    reason="受控重试配额已用完，安全终止",
                )
            pending.retry_authorized = True
            return GenericRecoveryDecision(
                recoverable=True,
                failure_type="confirmed_absent",
                allowed_actions=[pending.tool_name],
                requires_reconciliation=False,
                retry_authorized=True,
                reason="未发现状态变更，授权一次受控重试",
            )
        if status == "duplicate_present":
            pending.status = "failed"
            pending.side_effect_status = "duplicate_present"
            pending.retry_authorized = False
            return GenericRecoveryDecision(
                recoverable=False,
                failure_type="duplicate_present",
                allowed_actions=[],
                requires_reconciliation=False,
                retry_authorized=False,
                reason="检测到重复副作用，安全终止",
            )
        pending.status = "failed"
        pending.side_effect_status = "unexpected_present"
        pending.retry_authorized = False
        return GenericRecoveryDecision(
            recoverable=False,
            failure_type="unexpected_present",
            allowed_actions=[],
            requires_reconciliation=False,
            retry_authorized=False,
            reason="检测到意外副作用，安全终止",
        )

    def handle_reconciliation_failure(
        self,
        pending: PendingSideEffect,
        error: dict[str, Any],
    ) -> GenericRecoveryDecision:
        pending.status = "uncertain"
        pending.side_effect_status = "unknown"
        pending.retry_authorized = False
        pending.reconciliation_history.append(
            {"status": "reconciliation_failed", "error": deepcopy(error)}
        )
        return GenericRecoveryDecision(
            recoverable=False,
            failure_type="reconciliation_failed",
            allowed_actions=[],
            requires_reconciliation=True,
            retry_authorized=False,
            reason="状态对账失败，保持不确定状态并禁止重试",
        )


class GenericSideEffectMonitor:
    """Domain-general execution guard across all 14 WorkBench side-effect tools."""

    def __init__(
        self,
        *,
        enable_recovery: bool = False,
        require_read_before_write: bool = True,
        fact_store: VerifiedFactStore | None = None,
        require_calendar_check_for_free_slot: bool = False,
    ) -> None:
        self.enable_recovery = enable_recovery
        self.require_read_before_write = require_read_before_write
        self.fact_store = fact_store
        self.require_calendar_check_for_free_slot = require_calendar_check_for_free_slot
        self.read_call_count = 0
        self.admitted_side_effect_calls = 0
        self.blocked_side_effect_calls = 0
        self.reconciliation_calls = 0
        self.pending_by_id: dict[str, PendingSideEffect] = {}
        self.pending_by_fingerprint: dict[str, PendingSideEffect] = {}
        self.decisions: list[dict[str, Any]] = []
        self.recovery_results: list[dict[str, Any]] = []
        self.recovery_decisions: list[dict[str, Any]] = []
        self._action_seq = 0
        self.reconciler = GenericStateReconciler()
        self.recovery_manager = GenericRecoveryManager()

    def record_read(self) -> None:
        self.read_call_count += 1

    def _block(self, tool_name: str, reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        self.blocked_side_effect_calls += 1
        decision = {"allowed": False, "tool": tool_name, "reason": reason}
        if extra:
            decision.update(extra)
        self.decisions.append(decision)
        payload = {"ok": False, "code": "blocked", "reason": reason}
        if extra:
            payload.update(extra)
        return payload

    def has_uncertain_actions(self) -> bool:
        return any(p.status == "uncertain" for p in self.pending_by_id.values())

    def has_reconcilable_actions(self) -> bool:
        """Return True only when an uncertain action still requires reconciliation."""
        return any(
            p.status == "uncertain"
            and not p.retry_authorized
            and not any(
                h.get("status") == "reconciliation_failed"
                for h in p.reconciliation_history
            )
            for p in self.pending_by_id.values()
        )

    def has_failed_actions(self) -> bool:
        return any(p.status == "failed" for p in self.pending_by_id.values())

    def check_read_arguments(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Require observed emails for employee filters and full-email queries."""
        if self.fact_store is None:
            return None
        fields = list(_GROUNDED_READ_EMAIL_FIELDS.get(tool_name, ()))
        if tool_name in {"email.search_emails", "calendar.search_events"}:
            query = str(arguments.get("query", "") or "").strip()
            if _EMAIL_RE.fullmatch(query):
                fields.append("query")
        for field_name in fields:
            raw_value = str(arguments.get(field_name, "") or "").strip()
            if raw_value and raw_value.lower() not in self.fact_store.verified_emails:
                hint = (
                    "Call company_directory.find_email_address first, or search by person name."
                    if field_name == "query"
                    else "Call company_directory.find_email_address first to obtain the exact "
                    "verified email address before searching by assigned_to_email."
                )
                return {
                    "ok": False,
                    "code": "blocked",
                    "reason": "ungrounded_read_email_argument",
                    "field": field_name,
                    "value": raw_value,
                    "hint": f"Email '{raw_value}' was not found in verified tool observations. {hint}",
                    "verified_emails": sorted(self.fact_store.verified_emails)[:8],
                }
        return None

    def execute_side_effect(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        tool_fn: Callable[[], str],
        state_provider: Callable[[], Any],
        has_read_tools: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        """Validate and execute one side-effect tool.

        Returns ``(observation_dict, was_admitted_to_environment)``.
        """
        if self.require_read_before_write and has_read_tools and self.read_call_count == 0:
            return self._block(tool_name, "must_read_facts_before_side_effect"), False

        required_args = REQUIRED_NON_EMPTY_ARGS.get(tool_name, ())
        missing = [
            key
            for key in required_args
            if not str(arguments.get(key, "") or "").strip()
        ]
        if missing:
            return self._block(
                tool_name,
                "missing_required_arguments",
                {"missing": missing},
            ), False

        # Fact grounding and precondition guards are independent of subgoal tracking.
        if self.fact_store is not None:
            # 1. Verify employee/participant/recipient email addresses came from tool observations.
            email_fields = list(_GROUNDED_EMAIL_FIELDS.get(tool_name, ()))
            if (
                tool_name == "customer_relationship_manager.update_customer"
                and str(arguments.get("field", "")).strip() == "assigned_to_email"
            ):
                email_fields.append("new_value")
            for field_name in email_fields:
                raw_val = str(arguments.get(field_name, "") or "").strip()
                if raw_val and raw_val.lower() not in self.fact_store.verified_emails:
                    return self._block(
                        tool_name,
                        "ungrounded_email_argument",
                        {
                            "field": field_name,
                            "value": raw_val,
                            "hint": (
                                f"Email '{raw_val}' was not found in verified tool observations. "
                                "Call company_directory.find_email_address or search the relevant "
                                "records first to obtain the exact verified email address."
                            ),
                            "verified_emails": sorted(self.fact_store.verified_emails)[:8],
                        },
                    ), False

            # 2. Verify entity IDs for delete/update/forward/reply came from tool observations.
            id_field = _GROUNDED_ID_FIELDS.get(tool_name)
            if id_field:
                raw_id = str(arguments.get(id_field, "") or "").strip()
                if raw_id and raw_id not in self.fact_store.verified_ids:
                    return self._block(
                        tool_name,
                        "ungrounded_entity_id",
                        {
                            "field": id_field,
                            "value": raw_id,
                            "hint": (
                                f"ID '{raw_id}' was not found in verified tool observations. "
                                "Search for the target record first to obtain its exact 8-digit ID."
                            ),
                        },
                    ), False

            # 3. Require an unfiltered check of the target date before booking a free slot.
            if (
                tool_name == "calendar.create_event"
                and self.require_calendar_check_for_free_slot
            ):
                target_date = str(arguments.get("event_start", "") or "").strip()[:10]
                if not self.fact_store.has_checked_calendar_date(target_date):
                    date_hint = (
                        f'time_min="{target_date} 00:00:00", time_max="{target_date} 23:59:59"'
                        if len(target_date) == 10
                        else "for the target date"
                    )
                    return self._block(
                        tool_name,
                        "calendar_availability_not_checked",
                        {
                            "target_date": target_date,
                            "hint": (
                                f'Call calendar.search_events(query="", {date_hint}) first to '
                                "inspect all existing meetings on that date and find the earliest "
                                "non-overlapping free slot between 09:00 and 18:00."
                            ),
                        },
                    ), False

        fingerprint = make_action_fingerprint(tool_name, arguments)
        existing = self.pending_by_fingerprint.get(fingerprint)
        is_retry = False

        if existing is not None:
            if existing.status == "confirmed":
                return self._block(
                    tool_name,
                    "action_already_completed",
                    {"action_id": existing.action_id},
                ), False
            if existing.status == "rejected":
                return self._block(
                    tool_name,
                    "action_already_rejected",
                    {
                        "action_id": existing.action_id,
                        "hint": (
                            "Previous call with identical arguments was rejected by the tool. "
                            "Fix the invalid argument(s) before calling again."
                        ),
                    },
                ), False
            if not self.enable_recovery:
                return self._block(
                    tool_name,
                    "duplicate_action_fingerprint",
                    {"action_id": existing.action_id},
                ), False
            # Recovery enabled: only allow one retry after confirmed_absent + retry_authorized.
            if existing.retry_used:
                return self._block(
                    tool_name,
                    "retry_already_used",
                    {"action_id": existing.action_id},
                ), False
            if existing.side_effect_status != "confirmed_absent" or not existing.retry_authorized:
                return self._block(
                    tool_name,
                    "retry_requires_confirmed_absent_reconciliation",
                    {"action_id": existing.action_id},
                ), False
            is_retry = True

        # Snapshot ToolState right before invoking the underlying tool.
        before_snap = snapshot_tool_state(state_provider())
        if is_retry and existing is not None:
            pending = existing
            pending.retry_authorized = False
            pending.retry_used = True
            pending.attempt_count += 1
            pending.status = "attempted"
            pending.before_snapshot = before_snap
        else:
            self._action_seq += 1
            action_id = f"act_{self._action_seq:03d}"
            pending = PendingSideEffect(
                action_id=action_id,
                tool_name=tool_name,
                arguments=deepcopy(arguments),
                fingerprint=fingerprint,
                before_snapshot=before_snap,
            )
            self.pending_by_id[action_id] = pending
            self.pending_by_fingerprint[fingerprint] = pending

        self.admitted_side_effect_calls += 1
        self.decisions.append(
            {
                "allowed": True,
                "tool": tool_name,
                "action_id": pending.action_id,
                "is_retry": is_retry,
            }
        )

        try:
            raw_result = tool_fn()
        except Exception as exc:
            if not self.enable_recovery:
                pending.status = "failed"
                pending.side_effect_status = "unknown"
                return {
                    "ok": False,
                    "code": "action_exception",
                    "action_id": pending.action_id,
                    "reason": str(exc),
                }, True

            pending.status = "uncertain"
            pending.side_effect_status = "unknown"
            pending.retry_authorized = False
            decision = self.recovery_manager.classify_failure("action_outcome_unknown")
            self.recovery_decisions.append(asdict(decision))
            return {
                "ok": False,
                "code": "action_outcome_unknown",
                "action_id": pending.action_id,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "recoverable": decision.recoverable,
                "requires_reconciliation": decision.requires_reconciliation,
                "allowed_actions": decision.allowed_actions,
            }, True

        # Tool returned normally without exception.
        raw_text = str(raw_result)
        lowered = raw_text.lower()
        if any(pat in lowered for pat in _APP_REJECTION_PATTERNS):
            pending.status = "rejected"
            pending.side_effect_status = "confirmed_absent"
            pending.retry_authorized = False
            return {
                "ok": False,
                "code": "tool_rejected",
                "action_id": pending.action_id,
                "result": raw_text,
            }, True
        if self.fact_store is not None:
            self.fact_store.ingest_write_observation(raw_text)

        pending.status = "confirmed"
        pending.side_effect_status = "confirmed_present"
        pending.retry_authorized = False
        return {
            "ok": True,
            "action_id": pending.action_id,
            "result": raw_text,
        }, True

    def reconcile_action_state(
        self,
        action_id: str,
        state_provider: Callable[[], Any],
    ) -> dict[str, Any]:
        self.reconciliation_calls += 1
        pending = self.pending_by_id.get(action_id)
        if pending is None:
            # Convenience fallback: if only one uncertain action exists, resolve it.
            uncertain = [p for p in self.pending_by_id.values() if p.status == "uncertain"]
            if len(uncertain) == 1:
                pending = uncertain[0]
            else:
                return {
                    "ok": False,
                    "code": "reconciliation_not_allowed",
                    "reason": f"未找到待对账的 action_id: {action_id}",
                }
        if pending.status != "uncertain":
            return {
                "ok": False,
                "code": "reconciliation_not_allowed",
                "reason": f"动作 {pending.action_id} 当前状态为 {pending.status}，不需要对账",
            }
        try:
            after_snap = snapshot_tool_state(state_provider())
            reconciliation = self.reconciler.reconcile_action_state(
                pending.before_snapshot,
                after_snap,
                pending.tool_name,
                pending.arguments,
            )
            decision = self.recovery_manager.apply_reconciliation(pending, reconciliation)
            self.recovery_results.append(deepcopy(reconciliation))
            self.recovery_decisions.append(asdict(decision))
            return {
                "ok": True,
                "action_id": pending.action_id,
                "reconciliation": reconciliation,
                "decision": asdict(decision),
            }
        except Exception as exc:
            decision = self.recovery_manager.handle_reconciliation_failure(
                pending,
                {
                    "code": "reconciliation_failed",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            )
            self.recovery_decisions.append(asdict(decision))
            return {
                "ok": False,
                "code": "reconciliation_failed",
                "action_id": pending.action_id,
                "decision": asdict(decision),
            }


class MultiToolFaultInjector:
    """Deterministic fault injector for any side-effect tool in full WorkBench."""

    FAILURE_PHASES = {None, "before_write", "after_write", "reconciliation_failed"}

    def __init__(
        self,
        failure_phase: str | None = None,
        fail_on_call: int = 1,
        target_tool: str | None = None,
    ) -> None:
        if failure_phase not in self.FAILURE_PHASES:
            raise ValueError(f"未知故障阶段: {failure_phase}")
        if fail_on_call < 1:
            raise ValueError("fail_on_call 必须为正整数")
        self.failure_phase = failure_phase
        self.fail_on_call = fail_on_call
        self.target_tool = target_tool
        self.side_effect_call_count = 0
        self.injected_fault_count = 0
        self.reconciliation_fault_count = 0
        self.injected_tools: list[str] = []

    def invoke(self, tool_name: str, fn: Callable[[], str]) -> str:
        if tool_name not in SIDE_EFFECT_TOOL_SPECS:
            return fn()
        if self.target_tool is not None and tool_name != self.target_tool:
            return fn()

        self.side_effect_call_count += 1
        should_fail = self.side_effect_call_count == self.fail_on_call

        if should_fail and self.failure_phase in {"before_write", "reconciliation_failed"}:
            self.injected_fault_count += 1
            self.injected_tools.append(tool_name)
            raise ConnectionError(f"injected {self.failure_phase} transport failure on {tool_name}")

        result = fn()

        if should_fail and self.failure_phase == "after_write":
            self.injected_fault_count += 1
            self.injected_tools.append(tool_name)
            raise ConnectionError(f"injected after_write lost response on {tool_name}")

        return result

    def read_state_for_reconciliation(self, state_provider: Callable[[], Any]) -> Any:
        if self.failure_phase == "reconciliation_failed":
            self.reconciliation_fault_count += 1
            raise ConnectionError("injected reconciliation state query failure")
        return state_provider()


def resolve_task_tools(domains: list[str] | None, tool_selection: str = "domains_mapped") -> list[Any]:
    ensure_workbench_on_path()
    from src.evals.inference import _TOOLKIT_MAP, get_toolkits

    if tool_selection == "all" or not domains:
        return get_toolkits(list(_TOOLKIT_MAP))
    mapped = [DOMAIN_ALIASES.get(d, d) for d in domains]
    return get_toolkits(mapped)


def _generate_general_plan(
    route: Any,
    task: str,
    tools: list[Any],
    datetime_prefix: str,
    temperature: float = 0.0,
) -> dict[str, Any]:
    ensure_workbench_on_path()
    from src.evals.agent import _create_with_deadline, _get_openai_client

    read_tools = [t.name for t in tools if t.name not in SIDE_EFFECT_TOOL_SPECS]
    write_tools = [t.name for t in tools if t.name in SIDE_EFFECT_TOOL_SPECS]
    client = _get_openai_client(route.api_key, route.base_url)
    messages = [
        {
            "role": "system",
            "content": (
                f"{datetime_prefix}\n"
                "Convert the user's WorkBench request into a concise structured JSON plan. "
                "Do NOT invent IDs, email addresses, or tool outputs. "
                f"Available read tools: {', '.join(read_tools)}. "
                f"Available write tools: {', '.join(write_tools)}."
            ),
        },
        {"role": "user", "content": task},
    ]
    kwargs: dict[str, Any] = {
        "model": route.model_id,
        "messages": messages,
        "response_format": GENERAL_PLAN_RESPONSE_FORMAT,
        "max_tokens": 300,
    }
    if route.supports_temperature:
        kwargs["temperature"] = temperature
    response = _create_with_deadline(client, **kwargs)
    raw = response.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {
        "goal": task,
        "read_steps": ["Gather required facts using read tools"],
        "condition_to_check": "Verify all conditions in the user request before acting",
        "expected_write_tools": write_tools,
    }


def _generate_dynamic_subgoal_plan(
    route: Any,
    task: str,
    tools: list[Any],
    datetime_prefix: str,
    temperature: float = 0.0,
) -> dict[str, Any]:
    ensure_workbench_on_path()
    from src.evals.agent import _create_with_deadline, _get_openai_client

    read_tools = [t.name for t in tools if t.name not in SIDE_EFFECT_TOOL_SPECS]
    write_tools = [t.name for t in tools if t.name in SIDE_EFFECT_TOOL_SPECS]
    client = _get_openai_client(route.api_key, route.base_url)
    messages = [
        {
            "role": "system",
            "content": (
                f"{datetime_prefix}\n"
                "Decompose the user's WorkBench request into ordered, typed subgoals (read vs write) as strict JSON. "
                "Do NOT invent IDs, emails, or outputs. "
                "Include read subgoals for looking up employee emails (company_directory.find_email_address), "
                "checking calendar availability (calendar.search_events) before booking a free slot, "
                "and checking every condition mentioned in the task. "
                "Set is_conditional=true if the task has an if/unless condition that may require zero write actions. "
                "For mutually exclusive if/otherwise branches, do NOT duplicate write subgoals for both branches; "
                "describe the branch choice inside one subgoal. "
                f"Available read tools: {', '.join(read_tools)}. "
                f"Available write tools: {', '.join(write_tools)}."
            ),
        },
        {"role": "user", "content": task},
    ]
    kwargs: dict[str, Any] = {
        "model": route.model_id,
        "messages": messages,
        "response_format": DYNAMIC_SUBGOAL_PLAN_RESPONSE_FORMAT,
        "max_tokens": 500,
    }
    if route.supports_temperature:
        kwargs["temperature"] = temperature
    response = _create_with_deadline(client, **kwargs)
    raw = response.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("subgoals"), list) and parsed["subgoals"]:
            return parsed
    except json.JSONDecodeError:
        pass
    return {
        "goal": task,
        "is_conditional": bool(re.search(r"\b(if|unless)\b", task, flags=re.IGNORECASE)),
        "condition_expression": "Verify all conditions in user request",
        "subgoals": [
            {
                "id": "sg_1",
                "kind": "read",
                "tool_hint": read_tools[0] if read_tools else "",
                "description": "Gather required verified facts",
                "depends_on": [],
            }
        ],
    }


def _call_structured_safe(
    route: Any,
    system_prompt: str,
    messages: list[dict[str, Any]],
    tools_schema: list[dict[str, Any]],
    temperature: float,
) -> tuple[dict[str, Any], int]:
    """Call OpenAI-compatible native tool calling with safe JSON argument parsing."""
    ensure_workbench_on_path()
    from src.evals.agent import _create_with_deadline, _get_openai_client

    client = _get_openai_client(route.api_key, route.base_url)
    kwargs: dict[str, Any] = {
        "model": route.model_id,
        "messages": [{"role": "system", "content": system_prompt}] + messages,
        "tools": tools_schema,
        "max_tokens": 1024,
    }
    if route.supports_temperature:
        kwargs["temperature"] = temperature

    parse_errors = 0
    response = _create_with_deadline(client, **kwargs)
    msg = response.choices[0].message
    tool_calls: list[dict[str, Any]] = []
    if msg.tool_calls:
        for tc in msg.tool_calls:
            raw_args = tc.function.arguments or "{}"
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
                    parse_errors += 1
            except json.JSONDecodeError:
                parsed_args = {}
                parse_errors += 1
            tool_calls.append(
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": parsed_args,
                }
            )
    return {"content": msg.content or "", "tool_calls": tool_calls}, parse_errors


def _reconcile_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "reconcile_action_state",
            "description": (
                "Reconcile environment state after a write/side-effect tool returns "
                "action_outcome_unknown. Checks whether the state mutation occurred "
                "and determines whether a single controlled retry is authorized."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action_id": {
                        "type": "string",
                        "description": "The action_id returned by the uncertain side-effect call.",
                    }
                },
                "required": ["action_id"],
            },
        },
    }


def _format_calendar_observation_feedback(
    arguments: dict[str, Any], observation: str
) -> str | None:
    """Summarize calendar results using only the returned JSON, without state access."""
    query = str(arguments.get("query", "") or "").strip()
    stripped = observation.strip()
    if query and stripped == "[]":
        return (
            f'Note: calendar.search_events returned no matches for query="{query}". '
            "The `query` parameter filters by event_name or participant_email substring. "
            "To list all events in a date range (e.g., to find the first event or check "
            'free time slots), call calendar.search_events with query="".'
        )
    if query:
        return None
    try:
        events = json.loads(stripped)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(events, list) or not events:
        return None

    intervals: list[tuple[datetime, datetime]] = []
    event_dates: set[date] = set()
    for event in events:
        if not isinstance(event, dict):
            continue
        try:
            start = datetime.fromisoformat(str(event.get("event_start", "") or "").strip())
            duration = int(float(str(event.get("duration", "") or "").strip()))
            if duration <= 0:
                continue
            end = start + timedelta(minutes=duration)
        except (ValueError, OverflowError):
            continue
        # WorkBench uses local timestamps; avoid misleading clock-only summaries
        # for timezone-aware or overnight events.
        if start.tzinfo is not None or end.date() != start.date():
            return None
        event_dates.add(start.date())
        intervals.append((start, end))
    if len(event_dates) != 1 or not intervals:
        return None

    day = next(iter(event_dates))
    day_start = datetime.combine(day, datetime.min.time()).replace(hour=9)
    day_end = day_start.replace(hour=18)
    intervals.sort()
    merged: list[tuple[datetime, datetime]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        elif end > merged[-1][1]:
            merged[-1] = (merged[-1][0], end)

    busy_parts = [f"{start:%H:%M}-{end:%H:%M}" for start, end in merged]
    free_parts: list[str] = []
    cursor = day_start
    for start, end in merged:
        if end <= day_start:
            continue
        if start >= day_end:
            break
        if start > cursor:
            gap_minutes = int((start - cursor).total_seconds() // 60)
            free_parts.append(f"{cursor:%H:%M}-{start:%H:%M} ({gap_minutes}m)")
        cursor = max(cursor, min(end, day_end))
    if cursor < day_end:
        gap_minutes = int((day_end - cursor).total_seconds() // 60)
        free_parts.append(f"{cursor:%H:%M}-{day_end:%H:%M} ({gap_minutes}m)")
    free_text = ", ".join(free_parts) if free_parts else "none"
    return (
        f"[Schedule Summary for {day.isoformat()}] "
        f"Busy: {', '.join(busy_parts)} | Free (09:00-18:00): {free_text}\n"
        "Based only on returned events; omitted events are not checked."
    )


def run_full_workbench_task(
    *,
    method: str,
    model_name: str,
    tools: list[Any],
    task: str,
    datetime_prefix: str,
    max_iterations: int = 15,
    max_execution_time: float = 180.0,
    temperature: float = 0.0,
    fault_injector: MultiToolFaultInjector | None = None,
) -> dict[str, Any]:
    """Run one official WorkBench task under ``baseline``, ``improved_1``, ``improved_2_v2``, or ``improved_3``.

    Assumes caller resets thread-local ToolState before/after calling.
    """
    if method not in {"baseline", "improved_1", "improved_2_v2", "improved_3"}:
        raise ValueError(f"未知方法: {method}")

    ensure_workbench_on_path()
    from src.evals.actions import convert_intermediate_step_to_function_call
    from src.evals.agent import (
        ACT_WITHOUT_CONFIRMATION_SUFFIX,
        AGENT_STOPPED_MESSAGE,
        FINAL_ANSWER,
        _sanitize_tool_name,
        _sanitized_tool_schemas,
        resolve_route,
    )
    from src.tools.state import get_state

    route = resolve_route(model_name)
    tools_schema, original_by_sanitized = _sanitized_tool_schemas(tools)
    base_tools_schema = list(tools_schema)
    reconcile_schema = _reconcile_tool_schema()
    tool_map = {t.name: t for t in tools}
    has_read_tools = any(t.name not in SIDE_EFFECT_TOOL_SPECS for t in tools)
    available_write_tools = {t.name for t in tools if t.name in SIDE_EFFECT_TOOL_SPECS}

    planner_output: dict[str, Any] | None = None
    monitor: GenericSideEffectMonitor | None = None
    fact_store: VerifiedFactStore | None = None
    subgoal_tracker: SubgoalStateTracker | None = None

    if method == "baseline":
        system_prompt = datetime_prefix + " " + ACT_WITHOUT_CONFIRMATION_SUFFIX.strip()
    else:
        enable_recovery = method in {"improved_2_v2", "improved_3"}
        enable_dynamic_subgoals = method == "improved_3"
        enable_fact_grounding = method in {"improved_2_v2", "improved_3"}
        needs_free_slot = bool(_FREE_SLOT_TASK_RE.search(task))
        if enable_fact_grounding:
            fact_store = VerifiedFactStore(task_text=task)

        if enable_dynamic_subgoals:
            monitor = GenericSideEffectMonitor(
                enable_recovery=True,
                require_read_before_write=True,
                fact_store=fact_store,
                require_calendar_check_for_free_slot=needs_free_slot,
            )
            planner_output = _generate_dynamic_subgoal_plan(
                route, task, tools, datetime_prefix, temperature=temperature
            )
            subgoal_tracker = SubgoalStateTracker(
                planner_output, task, available_write_tools
            )
        else:
            monitor = GenericSideEffectMonitor(
                enable_recovery=enable_recovery,
                require_read_before_write=True,
                fact_store=fact_store,
                require_calendar_check_for_free_slot=(
                    needs_free_slot if enable_fact_grounding else False
                ),
            )
            planner_output = _generate_general_plan(
                route, task, tools, datetime_prefix, temperature=temperature
            )

        if enable_recovery:
            original_by_sanitized = dict(original_by_sanitized)
            original_by_sanitized["reconcile_action_state"] = "reconcile_action_state"

        base_guidance = (
            f"{datetime_prefix} {ACT_WITHOUT_CONFIRMATION_SUFFIX.strip()}\n"
            "You are a Planner-Guided ReAct Executor for WorkBench.\n"
            "Rules:\n"
            "- Always gather all required facts with read-only tools BEFORE calling any write/side-effect tool.\n"
            "- Never guess IDs, email addresses, dates, times, or counts.\n"
            "- Verify any conditional requirement (if/unless/otherwise, date ranges, free slots 09:00-18:00, thresholds). "
            "If the condition is not satisfied or no target exists, perform NO write tool calls and give your final answer.\n"
            "- Never repeat an identical write/side-effect call that already succeeded.\n"
        )
        if enable_dynamic_subgoals:
            base_guidance += (
                "Dynamic Subgoal & Fact-Grounding Rules:\n"
                "- Every email address or 8-digit entity ID passed to a write tool MUST come from verified tool observations "
                "(e.g., company_directory.find_email_address or search_* results). Never invent '@example.com' addresses.\n"
                "- Before booking a meeting at an earliest free/available time, call calendar.search_events for that date "
                "and pick the earliest non-overlapping slot between 09:00 and 18:00.\n"
                "- Track [Subgoal Progress] after every step. Complete ALL required write subgoals whose condition is satisfied "
                "before giving your final answer; if a search returned 5 records during a 'delete all' task, re-search after deleting.\n"
            )
        if enable_recovery:
            base_guidance += (
                "Recovery & Termination Rules:\n"
                "1. If a write/side-effect tool returns action_outcome_unknown, you MUST call "
                "reconcile_action_state(action_id=...) first. Never retry blindly without reconciliation.\n"
                "2. If reconcile_action_state returns confirmed_absent with retry_authorized=true, "
                "call that exact side-effect tool once as the controlled retry. Do not call reconcile_action_state again.\n"
                "3. If a write/side-effect tool returns ok=true, or reconcile_action_state returns confirmed_present, "
                "or a tool returns action_already_completed, do NOT call that exact write action again. "
                "If all required actions are complete, stop and provide your final answer.\n"
                "4. If reconcile_action_state returns duplicate_present, unexpected_present, or reconciliation_failed, "
                "stop further retries and explain the failure in your final answer.\n"
            )
        system_prompt = (
            base_guidance
            + f"Structured Plan: {json.dumps(planner_output, ensure_ascii=False)}"
        )

    messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
    admitted_steps: list[tuple[str, dict[str, Any]]] = []
    mutating_function_calls: list[str] = []
    all_function_calls: list[str] = []
    trace_steps: list[dict[str, Any]] = []
    total_tool_calls = 0
    side_effect_tool_calls = 0
    read_tool_calls = 0
    parse_error_count = 0
    start_time = time.time()
    output = ""
    error = ""

    for step_idx in range(1, max_iterations + 1):
        if time.time() - start_time > max_execution_time:
            output = AGENT_STOPPED_MESSAGE
            error = AGENT_STOPPED_MESSAGE
            break

        step_tools_schema = base_tools_schema
        if (
            monitor is not None
            and monitor.enable_recovery
            and monitor.has_reconcilable_actions()
        ):
            step_tools_schema = base_tools_schema + [reconcile_schema]
        try:
            response, step_parse_errors = _call_structured_safe(
                route, system_prompt, messages, step_tools_schema, temperature
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            output = AGENT_STOPPED_MESSAGE
            trace_steps.append(
                {
                    "step": step_idx,
                    "action": "llm_error",
                    "action_input": {},
                    "observation": error,
                }
            )
            break
        parse_error_count += step_parse_errors

        for tc in response["tool_calls"]:
            tc["name"] = _sanitize_tool_name(tc["name"])

        if not response["tool_calls"]:
            if (
                subgoal_tracker is not None
                and monitor is not None
                and fact_store is not None
            ):
                nudge = subgoal_tracker.check_completion_gate(monitor, fact_store)
                if nudge is not None and step_idx < max_iterations:
                    messages.append({"role": "assistant", "content": response["content"]})
                    messages.append({"role": "user", "content": nudge})
                    trace_steps.append(
                        {
                            "step": step_idx,
                            "action": "completion_gate_nudge",
                            "action_input": response["content"],
                            "observation": nudge,
                        }
                    )
                    continue
            output = response["content"]
            trace_steps.append(
                {
                    "step": step_idx,
                    "action": FINAL_ANSWER,
                    "action_input": output,
                    "observation": "",
                }
            )
            break

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": response["content"],
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                    },
                }
                for tc in response["tool_calls"]
            ],
        }
        messages.append(assistant_msg)

        tool_result_messages: list[dict[str, Any]] = []
        for tool_call in response["tool_calls"]:
            calendar_feedback: str | None = None
            action = str(original_by_sanitized.get(tool_call["name"], tool_call["name"]))
            action_input = (
                tool_call["arguments"] if isinstance(tool_call["arguments"], dict) else {}
            )
            total_tool_calls += 1

            if action == "reconcile_action_state" and monitor is not None:
                action_id = str(action_input.get("action_id", ""))
                state_reader = (
                    (lambda: fault_injector.read_state_for_reconciliation(get_state))
                    if fault_injector is not None
                    else get_state
                )
                obs_dict = monitor.reconcile_action_state(action_id, state_reader)
                observation = json.dumps(obs_dict, ensure_ascii=False)
                trace_steps.append(
                    {
                        "step": step_idx,
                        "action": action,
                        "action_input": action_input,
                        "observation": observation,
                    }
                )
                tool_result_messages.append(
                    {"role": "tool", "tool_call_id": tool_call["id"], "content": observation}
                )
                continue

            if action not in tool_map:
                observation = f"Tool '{action}' not found. Available tools: {', '.join(tool_map.keys())}"
                trace_steps.append(
                    {
                        "step": step_idx,
                        "action": action,
                        "action_input": action_input,
                        "observation": observation,
                    }
                )
                tool_result_messages.append(
                    {"role": "tool", "tool_call_id": tool_call["id"], "content": observation}
                )
                continue

            t = tool_map[action]
            str_input = {k: str(v) for k, v in action_input.items() if v is not None}
            is_side_effect = action in SIDE_EFFECT_TOOL_SPECS

            def _invoke_tool() -> str:
                raw_call = lambda: str(t(**str_input))
                if fault_injector is not None:
                    return fault_injector.invoke(action, raw_call)
                return raw_call()

            if is_side_effect:
                side_effect_tool_calls += 1
                if monitor is None:
                    # Baseline: direct unguarded execution.
                    try:
                        observation = _invoke_tool()
                        admitted_steps.append((action, str_input))
                        call_str = convert_intermediate_step_to_function_call(action, str_input)
                        all_function_calls.append(call_str)
                        mutating_function_calls.append(call_str)
                    except Exception as exc:
                        observation = f"Error calling {action}: {exc}"
                        # Under after_write the state changed; under before_write it did not.
                        if fault_injector is not None and fault_injector.failure_phase == "after_write":
                            admitted_steps.append((action, str_input))
                            call_str = convert_intermediate_step_to_function_call(action, str_input)
                            all_function_calls.append(call_str)
                            mutating_function_calls.append(call_str)
                else:
                    obs_dict, admitted = monitor.execute_side_effect(
                        tool_name=action,
                        arguments=str_input,
                        tool_fn=_invoke_tool,
                        state_provider=get_state,
                        has_read_tools=has_read_tools,
                    )
                    observation = json.dumps(obs_dict, ensure_ascii=False)
                    if admitted:
                        rejected = obs_dict.get("code") == "tool_rejected"
                        succeeded = bool(obs_dict.get("ok"))
                        if subgoal_tracker is not None:
                            subgoal_tracker.record_write(
                                action, succeeded=succeeded, rejected=rejected
                            )
                        if succeeded or rejected or (
                            fault_injector is not None
                            and fault_injector.failure_phase == "after_write"
                        ):
                            admitted_steps.append((action, str_input))
                            call_str = convert_intermediate_step_to_function_call(action, str_input)
                            all_function_calls.append(call_str)
                            mutating_function_calls.append(call_str)
            else:
                read_block = (
                    monitor.check_read_arguments(action, str_input)
                    if monitor is not None
                    else None
                )
                if read_block is not None:
                    observation = json.dumps(read_block, ensure_ascii=False)
                else:
                    read_tool_calls += 1
                    if monitor is not None:
                        monitor.record_read()
                    try:
                        observation = str(t(**str_input))
                    except Exception as exc:
                        observation = f"Error calling {action}: {exc}"
                    if fact_store is not None:
                        fact_store.ingest_read_observation(
                            action, observation, arguments=str_input
                        )
                    if subgoal_tracker is not None:
                        subgoal_tracker.record_read(action, observation)
                    admitted_steps.append((action, str_input))
                    all_function_calls.append(
                        convert_intermediate_step_to_function_call(action, str_input)
                    )
                    if method == "improved_2_v2" and action == "calendar.search_events":
                        calendar_feedback = _format_calendar_observation_feedback(
                            str_input, observation
                        )

            trace_steps.append(
                {
                    "step": step_idx,
                    "action": action,
                    "action_input": str_input,
                    "observation": observation,
                }
            )
            tool_content = observation
            if calendar_feedback:
                tool_content = f"{tool_content}\n{calendar_feedback}"
            if subgoal_tracker is not None and fact_store is not None:
                tool_content = f"{tool_content}\n{subgoal_tracker.progress_line(fact_store)}"
            tool_result_messages.append(
                {"role": "tool", "tool_call_id": tool_call["id"], "content": tool_content}
            )

        messages.extend(tool_result_messages)
    else:
        output = AGENT_STOPPED_MESSAGE
        error = AGENT_STOPPED_MESSAGE

    elapsed = round(time.time() - start_time, 3)
    final_snapshot = snapshot_tool_state(get_state())

    framework_success = not error
    if monitor is not None and (monitor.has_uncertain_actions() or monitor.has_failed_actions()):
        framework_success = False

    return {
        "method": method,
        "task": task,
        "output": output,
        "error": error,
        "elapsed_seconds": elapsed,
        "function_calls": all_function_calls,
        "mutating_function_calls": mutating_function_calls,
        "planner_output": planner_output,
        "steps": trace_steps,
        "agent_steps": len(trace_steps),
        "total_tool_calls": total_tool_calls,
        "read_tool_calls": read_tool_calls,
        "side_effect_tool_calls": side_effect_tool_calls,
        "admitted_side_effect_calls": (
            monitor.admitted_side_effect_calls
            if monitor is not None
            else (
                fault_injector.side_effect_call_count
                if fault_injector is not None
                else side_effect_tool_calls
            )
        ),
        "blocked_side_effect_calls": (
            monitor.blocked_side_effect_calls if monitor is not None else 0
        ),
        "reconciliation_calls": (
            monitor.reconciliation_calls if monitor is not None else 0
        ),
        "recovery_results": (
            deepcopy(monitor.recovery_results) if monitor is not None else []
        ),
        "recovery_decisions": (
            deepcopy(monitor.recovery_decisions) if monitor is not None else []
        ),
        "monitor_decisions": (
            deepcopy(monitor.decisions) if monitor is not None else []
        ),
        "has_uncertain_actions": (
            monitor.has_uncertain_actions() if monitor is not None else False
        ),
        "has_failed_actions": (
            monitor.has_failed_actions() if monitor is not None else False
        ),
        "subgoal_state": (
            subgoal_tracker.snapshot() if subgoal_tracker is not None else None
        ),
        "verified_facts": (
            fact_store.summary() if fact_store is not None else None
        ),
        "framework_success": framework_success,
        "parse_errors": parse_error_count,
        "final_state_snapshot": final_snapshot,
    }
