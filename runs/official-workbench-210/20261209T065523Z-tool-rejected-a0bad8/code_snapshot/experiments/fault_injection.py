"""Deterministic send-side fault injection for offline recovery tests."""

from __future__ import annotations

from typing import Any


class FaultInjectingSender:
    """Wrap a WorkBench-like state and fail one selected send call.

    ``before_write`` raises before the wrapped state changes.  ``after_write``
    lets the wrapped state append the email and then raises, modelling a lost
    response after the side effect has committed.
    """

    FAILURE_PHASES = {None, "before_write", "after_write"}

    def __init__(
        self,
        state: Any,
        failure_phase: str | None = None,
        fail_on_call: int = 1,
    ) -> None:
        if failure_phase not in self.FAILURE_PHASES:
            raise ValueError(f"未知故障阶段: {failure_phase}")
        if fail_on_call < 1:
            raise ValueError("fail_on_call 必须为正整数")

        self.state = state
        self.failure_phase = failure_phase
        self.fail_on_call = fail_on_call
        self.call_count = 0

    def send_email(self, recipient: str, subject: str, body: str) -> Any:
        self.call_count += 1
        should_fail = self.call_count == self.fail_on_call

        if should_fail and self.failure_phase == "before_write":
            raise ConnectionError("injected transport failure before write")

        result = self.state.send_email(recipient, subject, body)

        if should_fail and self.failure_phase == "after_write":
            raise ConnectionError("response lost after commit")

        return result
