"""The eval dashboard renders stored results, so it must escape them."""

from __future__ import annotations

import json

from backend.app import eval_dashboard


def test_dashboard_escapes_values_from_result_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(eval_dashboard, "RESULTS_DIR", tmp_path)
    hostile = "<img src=x onerror=alert(1)>"
    (tmp_path / "hybrid.json").write_text(
        json.dumps(
            {
                "mode": "hybrid",
                "n_queries": hostile,
                "n_answerable": 1,
                "avg_precision_at_3": 1.0,
                "avg_recall_at_3": 1.0,
                "p50_latency_s": 0.1,
                "p95_latency_s": 0.2,
                "estimated_cost": {"total_cost_usd": 0.001},
                "per_query": [
                    {
                        "query": "q",
                        "category": hostile,
                        "precision_at_3": 1.0,
                        "recall_at_3": 1.0,
                        "expected_title": "Shipping policy",
                        "retrieved_titles": ["Shipping policy"],
                    }
                ],
            }
        )
    )

    html = eval_dashboard.render_dashboard()

    assert hostile not in html
    assert "&lt;img" in html
