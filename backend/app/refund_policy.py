"""Refund eligibility as a pure decision.

The rule used to live inside the `request_refund` tool, which meant it could
only be exercised through the agent. It is now a function of (order, reason)
that anyone can test, and the agent only explains the decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MIN_REASON_LENGTH = 3


@dataclass(frozen=True)
class RefundDecision:
    approved: bool
    reason_code: str
    message: str
    reference: str | None = None

    def as_tool_result(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "approved": self.approved,
            "message": self.message,
            "reason_code": self.reason_code,
        }
        if self.reference is not None:
            result["reference"] = self.reference
        return result


def decide_refund(order: dict[str, Any] | None, reason: str) -> RefundDecision:
    """Decide a refund request. Pure: no storage, no model, no side effects."""
    if order is None:
        return RefundDecision(
            approved=False,
            reason_code="order_not_found",
            message="No order found for that order ID.",
        )
    if not order.get("delivered", False):
        return RefundDecision(
            approved=False,
            reason_code="not_delivered",
            message="Refunds can only start after delivery in the current release.",
        )
    if len((reason or "").strip()) < MIN_REASON_LENGTH:
        return RefundDecision(
            approved=False,
            reason_code="reason_required",
            message="A refund reason is required.",
        )
    order_id = str(order.get("order_id", ""))
    return RefundDecision(
        approved=True,
        reason_code="approved",
        message=f"Refund request created for {order_id}.",
        reference=f"RFD-{order_id[-4:]}",
    )
