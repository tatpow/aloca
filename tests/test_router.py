"""Unit tests for Stage 1B router helpers."""

from __future__ import annotations

from src.router.router_exp import assign_utility_label, make_tfidf_router


def test_assign_utility_label_abstention() -> None:
    # Base already solves -> abstain (k=0)
    assert assign_utility_label({0: 1, 1: 1, 2: 0, 3: 1}) == 0
    # Nobody solves -> abstain (k=0)
    assert assign_utility_label({0: 0, 1: 0, 2: 0, 3: 0}) == 0
    # Specialist strictly beats base -> pick specialist
    assert assign_utility_label({0: 0, 1: 0, 2: 1, 3: 0}) == 2
    assert assign_utility_label({0: 0, 1: 0, 2: 0, 3: 1}) == 3
    # On ties, preferred_k wins instead of integer ordering 1 < 3
    assert assign_utility_label({0: 0, 1: 1, 2: 0, 3: 1}, preferred_k=3) == 3
    assert assign_utility_label({0: 0, 1: 1, 2: 1, 3: 0}, preferred_k=2) == 2


def test_make_tfidf_router_smoke() -> None:
    clf = make_tfidf_router()
    x = [
        "SELECT name FROM users WHERE id = 1",
        "SELECT COUNT(*) FROM orders",
        "Call get_weather API with city parameter",
        "Invoke send_email function with recipient",
    ]
    y = [1, 1, 2, 2]
    clf.fit(x, y)
    assert int(clf.predict(["SELECT id FROM table"])[0]) == 1
    assert int(clf.predict(["Call get_weather function"])[0]) == 2
