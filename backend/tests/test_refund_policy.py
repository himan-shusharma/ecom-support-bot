"""Refund eligibility is a pure decision, testable without a model or storage."""

from __future__ import annotations

from backend.app.refund_policy import decide_refund

DELIVERED = {"order_id": "ORD-1002", "delivered": True}
SHIPPED = {"order_id": "ORD-1001", "delivered": False}


def test_unknown_order_is_rejected() -> None:
    decision = decide_refund(None, "arrived damaged")
    assert decision.approved is False
    assert decision.reason_code == "order_not_found"


def test_undelivered_order_is_rejected_before_reason() -> None:
    decision = decide_refund(SHIPPED, "")
    assert decision.approved is False
    assert decision.reason_code == "not_delivered"


def test_missing_reason_is_rejected() -> None:
    for reason in ("", "   ", "ab"):
        decision = decide_refund(DELIVERED, reason)
        assert decision.approved is False
        assert decision.reason_code == "reason_required"


def test_delivered_order_with_reason_is_approved() -> None:
    decision = decide_refund(DELIVERED, "screen arrived cracked")
    assert decision.approved is True
    assert decision.reason_code == "approved"
    assert decision.reference == "RFD-1002"
    assert decision.as_tool_result()["reference"] == "RFD-1002"


def test_policy_does_not_mutate_the_order() -> None:
    order = dict(DELIVERED)
    decide_refund(order, "damaged")
    assert order == DELIVERED
