"""CPU checks for the second 03A repair: integrity, duplicate JSON keys, and peak values."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsi"))

from matching_evaluator import load_json  # noqa: E402
from step_03a_baseline import _import_agent  # noqa: E402
from step_03a_execute import duplicate_json_cases, integrity_and_unknown_cases  # noqa: E402
from step_03a_predictor import (  # noqa: E402
    cache_only_decision,
    classify_prediction,
    online_on_miss,
    peak_contract_cases,
    predictor_canonical,
)


def _case(cases: list[dict], name: str) -> dict:
    return next(item for item in cases if item["name"] == name)


def _unpublished(case: dict) -> None:
    assert case["predictions_written"] is False
    assert case["predictions_file_exists"] is False
    assert case["evaluation_report_exists"] is False
    assert case["score_published"] is False
    assert case["input_unchanged"] is True
    assert case["pair_id"] == 0
    assert case["record_id"] == "rec-0"
    assert case["elapsed_seconds"] >= 0
    assert "rec-1" not in case["trace_record_ids"]


def test_integrity_exceptions_stop_publication_and_unknown_errors_stay_unclassified(tmp_path: Path):
    agent = _import_agent()
    assert agent._classify_execution_exception("tool_execute", "count_atoms", agent.TaskInputError("bad")) == (
        "integrity",
        "tool_execute",
        False,
    )
    assert agent._classify_execution_exception("tool_execute", "count_atoms", ValueError("unknown")) == (
        "unclassified",
        "tool_execute",
        False,
    )
    assert agent._classify_execution_exception("tool_execute", "count_atoms", RuntimeError("named"))[2] is True
    assert agent._classify_execution_exception("model_generate", None, TimeoutError("budget")) == (
        "timeout",
        "model_generate",
        True,
    )

    cases = integrity_and_unknown_cases(tmp_path)
    for name, stage, exception_type in (
        ("create_task_input", "tool_create", "TaskInputError"),
        ("create_profile", "tool_create", "ProfileRejected"),
        ("execute_task_input", "tool_execute", "TaskInputError"),
        ("execute_profile", "tool_execute", "ProfileRejected"),
        ("generate_profile", "model_generate", "ProfileRejected"),
    ):
        case = _case(cases, name)
        _unpublished(case)
        assert case["failure_stage"] == stage
        assert case["exception_type"] == exception_type
        assert case["fail_reason"] is None
        assert case["classified"] is False
        assert case["attempts"][-1]["outcome"] == exception_type
        assert case["attempts"][-1]["stage"] == stage
        assert case["errors"][0]["code"] == exception_type
        assert "rec-0" in case["errors"][0]["detail"]
        assert "timeout" not in case["errors"][0]["detail"]

    for name in ("create_task_input", "create_profile"):
        released = _case(cases, name)["released"]
        assert released["count_atoms"] == 1
        assert released["spectral_match"] == 0
        assert _case(cases, name)["raw_final_text"] is None

    for name in ("execute_task_input", "execute_profile", "generate_profile"):
        released = _case(cases, name)["released"]
        assert released == {
            "count_atoms": 1,
            "spectral_match": 1,
            "check_substructure": 1,
            "functional_group_scan": 1,
        }
    assert "count_atoms" in _case(cases, "execute_task_input")["raw_final_text"]

    unknown = _case(cases, "execute_value_error")
    _unpublished(unknown)
    assert unknown["fail_reason"] == "unclassified"
    assert unknown["classified"] is False
    assert unknown["failure_stage"] == "tool_execute"
    assert unknown["attempts"][-1]["outcome"] == "ValueError"
    assert unknown["errors"] == [{"code": "unclassified_execution", "detail": "rec-0"}]
    assert unknown["released"]["count_atoms"] == 1
    assert not (tmp_path / "execute_value_error" / "predictions.json").exists()


def test_duplicate_json_keys_are_refused_by_the_file_entry_and_shard_merge(tmp_path: Path):
    report = duplicate_json_cases(tmp_path)
    expected_keys = {
        "true_then_zero": "pair_id",
        "same_value_pair_id": "pair_id",
        "duplicate_task_field": "candidate_smiles",
        "duplicate_physical_field": "delta (ppm)",
    }
    for row in report["rows"]:
        assert row["predictions_written"] is False
        assert row["predictions_file_exists"] is False
        assert row["evaluation_report_exists"] is False
        assert row["score_published"] is False
        assert row["input_unchanged"] is True
        assert row["errors"][0]["code"] == "duplicate_json_key"
        assert row["errors"][0]["detail"] == f"model_inputs.jsonl:1:{expected_keys[row['name']]}"
        original = (tmp_path / row["name"] / "model_inputs.jsonl").read_text(encoding="utf-8")
        assert original.count(f'"{expected_keys[row["name"]]}"') >= 2

    assert report["legal_alias_predictions_written"] is True
    assert report["legal_alias_pair_id"] == 0
    assert report["legal_alias_evaluate_exit"] == 0
    alias_report = load_json(tmp_path / "legal_alias" / "evaluation_report.json")
    assert alias_report["integrity"]["status"] == "passed"
    assert alias_report["formal_primary_published"] is True

    assert report["legal_line_predictions_written"] is True
    assert report["legal_line_pair_id"] == 0
    assert report["legal_line_evaluate_exit"] == 0
    legal_report = load_json(tmp_path / "legal_line" / "evaluation_report.json")
    assert legal_report["formal_primary_published"] is True

    assert report["conflict_alias_predictions_written"] is False
    assert report["conflict_alias_input_unchanged"] is True
    assert report["conflict_alias_errors"][0]["code"] == "pair_id_conflict"
    assert not (tmp_path / "conflict_alias" / "predictions.json").exists()

    assert report["shard_duplicate_rows"] == []
    assert any("pair_id" in item["detail"] and item["detail"].startswith("shard_0.jsonl:") for item in report["shard_duplicate_errors"])
    assert report["shard_legal_pair_ids"] == [0, 2]
    assert report["shard_legal_errors"] == []
    raw_duplicate = (tmp_path / "shard_duplicate" / "shard_0.jsonl").read_text(encoding="utf-8")
    assert '"pair_id":true' in raw_duplicate and '"pair_id":0' in raw_duplicate


def test_cache_readiness_rejects_peaks_the_runtime_cannot_consume():
    report = peak_contract_cases()
    by_name = {item["name"]: item for item in report["cases"]}
    refused = {
        "empty_object",
        "string",
        "nan",
        "infinity",
        "bool",
        "wrong_container",
        "required_empty",
        "other_nucleus_bad",
        "ok_false",
    }
    accepted = {"legal", "zero_negative_duplicate", "unobserved_missing"}
    assert {name for name, item in by_name.items() if item["status"] == "invalid_format"} >= {
        "empty_object",
        "string",
        "nan",
        "infinity",
        "bool",
        "wrong_container",
        "other_nucleus_bad",
    }
    assert by_name["required_empty"]["status"] == "nucleus_gap"
    assert by_name["ok_false"]["status"] == "ok_false"
    for name in refused:
        assert by_name[name]["cache_only_ready"] is False
        assert by_name[name]["refused_before_inference"] is True
        assert by_name[name]["network_requests"] == 0
        assert by_name[name]["status"] != "success"
    for name in accepted:
        assert by_name[name]["status"] == "success"
        assert by_name[name]["cache_only_ready"] is True
        assert by_name[name]["refused_before_inference"] is False

    assert report["runtime"]["legal"] == {
        "raised": None,
        "similarity": 1.0,
        "ok": True,
        "network_requests": 0,
    }
    assert report["runtime"]["empty_object"]["raised"] == "TypeError"
    assert report["runtime"]["string"]["raised"] == "ValueError"
    assert report["runtime"]["nan"]["raised"] is None
    assert report["runtime"]["nan"]["similarity"] == 0.0
    assert report["runtime"]["nan"]["ok"] is True
    assert by_name["nan"]["status"] == "invalid_format"
    assert report["network_requests"] == 0
    assert report["formal_strategy_selected"] is False

    task = {
        "candidate_smiles": "CCO",
        "c_nmr_peaks": [{"delta (ppm)": 57.8}],
        "h_nmr_peaks": [],
    }
    bad = {"ok": True, "c_peaks": [{}], "h_peaks": []}
    assert classify_prediction(bad, task) == "invalid_format"
    decision = cache_only_decision([classify_prediction(bad, task)])
    assert decision["refused_before_inference"] is True
    assert decision["ready"] is False

    class Stub:
        def __init__(self):
            self.calls = []

        def predict(self, smiles, **params):
            self.calls.append(smiles)

    stub = Stub()
    policy = {"selected": "online_on_miss", "enabled": True, "backend": "stub"}
    hit = online_on_miss("CCO", task, {"CCO": {"ok": True, "c_peaks": [57.8], "h_peaks": []}}, policy, stub, predictor_canonical())
    assert hit["dispatched"] is False
    assert hit["network_requests"] == 0
    missed = online_on_miss("CCO", task, {"CCO": bad}, policy, stub, predictor_canonical())
    assert missed["dispatched"] is True
    assert missed["status"] == "invalid_format"
    assert missed["network_requests"] == 0
    assert stub.calls == ["CCO"]
