"""Positive and negative tests for the Aloca anti-leakage auditor."""

from __future__ import annotations

from pathlib import Path

from src.data.anti_leakage import (
    audit_bfcl_splits,
    audit_bird_splits,
    audit_ood_and_mixed,
)
from src.data.schemas import write_jsonl


def test_bird_auditor_catches_injected_db_leak(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "train.jsonl", [{"id": "1", "group_id": "shared_db"}])
    write_jsonl(tmp_path / "route.jsonl", [{"id": "2", "group_id": "route_db"}])
    write_jsonl(tmp_path / "test_dev.jsonl", [{"id": "3", "group_id": "shared_db"}])
    write_jsonl(tmp_path / "test_mini_dev.jsonl", [{"id": "4", "group_id": "mini_db"}])

    res = audit_bird_splits(tmp_path)
    assert res["passed"] is False
    assert "shared_db" in res["overlaps"]["train_vs_test_dev"]


def test_bfcl_auditor_catches_injected_func_leak(tmp_path: Path) -> None:
    write_jsonl(
        tmp_path / "train.jsonl",
        [{"id": "1", "group_id": "c1", "metadata": {"function_names": ["get_weather"]}}],
    )
    write_jsonl(
        tmp_path / "route.jsonl",
        [{"id": "2", "group_id": "c2", "metadata": {"function_names": ["safe_fn"]}}],
    )
    write_jsonl(
        tmp_path / "test_single_turn.jsonl",
        [{"id": "3", "group_id": "t1", "metadata": {"function_names": ["get_weather"]}}],
    )
    write_jsonl(tmp_path / "test_multi_turn.jsonl", [])

    res = audit_bfcl_splits(tmp_path)
    assert res["passed"] is False
    assert "get_weather" in res["overlaps"]["train_vs_test_functions"]


def test_real_processed_splits_pass_zero_leakage() -> None:
    bird_dir = Path("data/processed/bird_sql")
    bfcl_dir = Path("data/processed/bfcl_tools")
    ood_dir = Path("data/processed/ood")
    mixed_dir = Path("data/processed/mixed")
    assert bird_dir.exists() and bfcl_dir.exists() and ood_dir.exists() and mixed_dir.exists()

    assert audit_bird_splits(bird_dir)["passed"] is True
    assert audit_bfcl_splits(bfcl_dir)["passed"] is True
    assert audit_ood_and_mixed(ood_dir, mixed_dir, bird_dir)["passed"] is True
