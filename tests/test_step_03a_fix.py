"""CPU checks for the step 03A predictor, identity, and execution-boundary repair."""

from __future__ import annotations

import asyncio
import inspect
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsi"))

from step_03a_baseline import (  # noqa: E402
    A0_PROFILE,
    ANSWER_NO,
    ScriptedModel,
    ScriptedTokenizer,
    _import_agent,
    four_tools,
    future_run,
    standalone_prediction,
)
from step_03a_execute import (  # noqa: E402
    boundary_demonstration,
    identity_demonstration,
    merge_prediction_rows,
    shard_groups,
)
from step_03a_identity import InputIdentityError, require_pair_id  # noqa: E402
from step_03a_predictor import (  # noqa: E402
    cache_only_decision,
    classify_prediction,
    lookup_cached_prediction,
    online_on_miss,
    predictor_canonical,
    readiness_flags,
    spectral_match_without_prediction,
)

PYTHON = "/fs_mol/cxq/conda_env/JPsft/bin/python"
CLI = REPO / "scripts" / "rsi" / "step_03a_prepare_baseline.py"
ENV = os.environ.copy()
ENV["PYTHONDONTWRITEBYTECODE"] = "1"
ENV["CUDA_VISIBLE_DEVICES"] = ""


def _task(candidate: str = "CCO") -> dict:
    return {
        "candidate_smiles": candidate,
        "c_nmr_peaks": [{"delta (ppm)": 57.8}],
        "h_nmr_peaks": [{"delta": 1.2, "centroid": 1.2, "nH": 3, "category": "t"}],
        "nmr_solvent": "CDCl3",
        "nmr_frequency": "400 MHz",
        "nmr_frequency_nucleus": "1H",
        "experimental_total_nH": 3,
    }


def test_cache_miss_is_not_a_measured_similarity():
    canonical = predictor_canonical()
    direct = {"CCO": {"ok": True, "c_peaks": [57.0], "h_peaks": [1.2]}}
    prediction, via = lookup_cached_prediction("CCO", direct, canonical)
    assert via == "direct"
    assert classify_prediction(prediction, _task()) == "success"
    prediction, via = lookup_cached_prediction("OCC", direct, canonical)
    assert via == "canonical_key"
    rescan = {"OCC": {"ok": True, "c_peaks": [57.0], "h_peaks": [1.2]}}
    prediction, via = lookup_cached_prediction("CCO", rescan, canonical)
    assert via == "canonical_rescan"
    assert classify_prediction(None, _task()) == "missing"
    assert classify_prediction({"ok": False, "c_peaks": [], "h_peaks": []}, _task()) == "ok_false"
    assert classify_prediction({"ok": True, "c_peaks": [], "h_peaks": [1.2]}, _task()) == "nucleus_gap"
    decision = cache_only_decision(["success", "missing"])
    assert decision["refused_before_inference"] is True
    assert decision["network_requests"] == 0
    observed = spectral_match_without_prediction(_task("CCO"), {})
    assert observed == {
        "similarity": 0.0,
        "ok": False,
        "note": "no predicted spectrum available for this candidate (cache miss / prediction failed)",
        "pred_ok": False,
        "allow_remote_predict": False,
        "network_requests": 0,
        "measured_low_similarity": False,
    }


def test_online_stub_does_not_call_the_network(monkeypatch):
    def fail_open(*_args, **_kwargs):
        raise AssertionError("network prediction request")

    monkeypatch.setattr("urllib.request.urlopen", fail_open)
    canonical = predictor_canonical()

    class Stub:
        def __init__(self):
            self.calls = []

        def predict(self, smiles, **params):
            self.calls.append({"smiles": smiles, **params})

    stub = Stub()
    policy = {
        "selected": "online_on_miss",
        "enabled": True,
        "backend": "stub",
        "backend_version": "stub-not-a-service",
        "solvent": "CDCl3",
        "timeout_s": 60,
    }
    dispatched = online_on_miss("CCC", _task("CCC"), {}, policy, stub, canonical)
    assert dispatched["dispatched"] is True
    assert dispatched["network_requests"] == 0
    assert stub.calls == [{
        "smiles": "CCC",
        "solvent": "CDCl3",
        "timeout_s": 60,
        "backend_version": "stub-not-a-service",
    }]
    refused = online_on_miss("CCC", _task("CCC"), {}, {**policy, "backend": "http"}, stub, canonical)
    assert refused["refused"] is True
    assert refused["network_requests"] == 0
    assert len(stub.calls) == 1


def test_passing_asset_checks_do_not_make_inference_ready():
    flags = readiness_flags(
        asset_lock_ok=True,
        data_integrity_ok=True,
        synthetic_contract_ok=True,
        cache_complete=False,
        strategy_selected=False,
        backend_bound=False,
    )
    assert flags["real_inference_ready"] is False
    assert flags["asset_lock_ok"] is True
    complete_but_unselected = readiness_flags(
        asset_lock_ok=True,
        data_integrity_ok=True,
        synthetic_contract_ok=True,
        cache_complete=True,
        strategy_selected=False,
        backend_bound=False,
    )
    assert complete_but_unselected["real_inference_ready"] is False


def test_profile_safety_default_stays_separate_from_the_production_default(monkeypatch):
    agent = _import_agent()
    assert inspect.signature(agent.load_tools).parameters["allow_remote_predict"].default is True
    seen = {}

    def fake_load_tools(**kwargs):
        seen.update(kwargs)
        return four_tools()

    monkeypatch.setattr(agent, "load_tools", fake_load_tools)
    asyncio.run(agent.run_agent(
        ScriptedTokenizer([ANSWER_NO]),
        ScriptedModel(),
        _task(),
        profile=A0_PROFILE,
    ))
    assert seen["allow_remote_predict"] is False


def test_illegal_pair_id_is_not_coerced_or_scored(tmp_path: Path):
    assert "int(pair_id)" not in inspect.getsource(standalone_prediction)
    assert "int(row" not in inspect.getsource(merge_prediction_rows)
    assert "int(pair" not in inspect.getsource(merge_prediction_rows)
    for value in (True, False, 1.9, 1.0, "1", None, "", -1):
        try:
            require_pair_id(value)
        except InputIdentityError as exc:
            assert exc.errors[0]["code"] == "illegal_pair_id"
        else:
            raise AssertionError(f"{value!r} was accepted")
    try:
        standalone_prediction(
            pair_id=True,
            record_id="rec-1",
            run_id="synthetic-identity",
            raw_final_text=ANSWER_NO,
            fail_reason=None,
            observed_task_sha256=None,
            reconstructed_answer=None,
            tool_calls=None,
            elapsed_seconds=None,
        )
    except InputIdentityError:
        pass
    else:
        raise AssertionError("True was written as a pair id")
    report = identity_demonstration(tmp_path / "identity")
    assert [case["before_legacy_int"] for case in report["coerced_values"]] == [1, 1, 1]
    for case in report["coerced_values"]:
        assert case["after_predictions_written"] is False
        assert case["after_score_published"] is False
        assert case["predictions_file_exists"] is False
        assert case["evaluation_report_exists"] is False
        assert case["errors"][0]["code"] == "illegal_pair_id"
    assert report["alias_conflict_predictions_written"] is False
    assert report["string_alias_predictions_written"] is False
    assert any(item["code"] == "illegal_pair_id" for item in report["string_not_hidden_by_int_alias"])
    legal = require_pair_id(0)
    assert legal == 0 and type(legal) is int


def test_file_entry_keeps_failures_and_leaves_unscheduled_rows_missing(tmp_path: Path):
    rows = [{"_resolved_pair_id": pair} for pair in (0, 1, 2)]
    groups = shard_groups(rows)
    assert [row["_resolved_pair_id"] for row in groups[0]] == [2, 0]
    assert [row["_resolved_pair_id"] for row in groups[1]] == [1]
    report = boundary_demonstration(tmp_path / "boundary")
    assert report["normal"]["merged_pair_ids"] == [0, 1]
    assert report["normal"]["shard_pair_ids"] == [[1], [0]]
    assert report["normal"]["evaluate_exit"] == 0
    assert report["normal"]["pair_id_zero_type"] == "int"
    created = report["create_failure"]
    assert created["pair_id"] == 0
    assert created["fail_reason"].startswith("tool_create:spectral_match:RuntimeError")
    assert created["answer"] == ""
    assert created["released"]["count_atoms"] == 1
    assert created["released"]["spectral_match"] == 0
    assert created["tool_create_attempts"] == 2
    assert created["tool_creates"] == 1
    assert created["tool_executions"] == 0
    executed = report["execute_failure"]
    assert executed["fail_reason"].startswith("tool_execute:count_atoms:RuntimeError")
    assert executed["tool_execute_attempts"] == 1
    assert executed["tool_executions"] == 0
    assert executed["tokens_recorded"] is False
    assert executed["elapsed_seconds"] > 0
    assert report["generate_failure"]["fail_reason"] == "model_generate:RuntimeError"
    assert report["generate_failure"]["answer"] == ""
    assert report["generate_failure"]["released_count_atoms"] == 1
    assert report["timeout"]["fail_reason"] == "timeout"
    assert report["timeout"]["pred_label"] is None
    assert report["timeout"]["invalid_reason"] == "timeout"
    assert report["timeout"]["answer"] == ""
    assert report["unscheduled"]["prediction_record_ids"] == ["rec-0"]
    assert "timeout" not in report["unscheduled"]["fail_reasons"]
    assert report["unscheduled"]["evaluate_exit"] != 0
    assert report["unscheduled"]["formal_primary_published"] is False
    assert "missing_prediction" in report["unscheduled"]["errors"]
    assert report["unclassified"]["predictions_file_exists"] is False
    assert report["unclassified"]["trace_record_id"] == "rec-0"
    assert report["unclassified"]["attempt_count"] > 0
    assert report["integrity"]["predictions_file_exists"] is False
    assert report["integrity"]["evaluation_report_exists"] is False
    assert report["integrity"]["errors"][0]["code"] == "task_hash_mismatch"


def test_execute_inputs_cli_rejects_a_string_pair_id(tmp_path: Path):
    identity_demonstration(tmp_path / "seed")
    source = tmp_path / "seed" / "string_1"
    completed = subprocess.run(
        [PYTHON, "-B", str(CLI), "execute-inputs", "--out", str(source), "--run-id", "synthetic-identity"],
        cwd=REPO,
        env=ENV,
        text=True,
        capture_output=True,
    )
    assert completed.returncode != 0
    assert "predictions_written=False" in completed.stdout
    assert not (source / "predictions.json").exists()


def test_future_run_plan_is_not_a_baseline_command():
    planned = future_run("search-dev", execute=False)
    assert planned["formal_baseline_command"] is False
    assert planned["real_backend"] == "not_connected"
    assert "plan only" in planned["reason"]
    assert "pending" in planned["reason"]
    refused = future_run("search-dev", execute=True)
    assert refused["refused"] is True
    assert "does not load a model" in refused["reason"]
