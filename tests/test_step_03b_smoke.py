"""CPU checks for the step 03B smoke entry. These tests do not load A0 or call a predictor."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsi"))

from step_03a_execute import read_jsonl_strict  # noqa: E402
from step_03b_smoke import (  # noqa: E402
    DOMAIN,
    RunClock,
    cache_coverage,
    enforce_item_timeout,
    execution_binding,
    fill_selected_cache,
    job_envelope,
    load_approved_config,
    merge_prediction_rows,
    model_loaded_from_evidence,
    observation_sha256,
    ordered_id_sha256,
    prepare,
    publication_decision,
    retain_started,
    retry_allowed,
    run,
    select_rows,
    verify_selection,
    wait_for_item_result,
)

CONFIG = REPO / "docs" / "rsi" / "step_03b" / "run_config.json"
SOURCE = REPO / "rsi_runs" / "step_02b3_20261126T230922+0800" / "search-dev" / "model_inputs.jsonl"
PYTHON = "/fs_mol/cxq/conda_env/JPsft/bin/python"


def _task(smiles: str = "CCO", *, carbon: bool = True, hydrogen: bool = True) -> dict:
    return {
        "candidate_smiles": smiles,
        "c_nmr_peaks": [{"delta (ppm)": 57.8}] if carbon else [],
        "h_nmr_peaks": [{"delta": 1.2, "centroid": 1.2, "nH": 3, "category": "t"}] if hydrogen else [],
        "nmr_solvent": "CDCl3",
        "nmr_frequency": "400 MHz",
        "nmr_frequency_nucleus": "1H",
        "experimental_total_nH": 3,
    }


def _row(record_id: str, smiles: str = "CCO") -> dict:
    return {"record_id": record_id, "pair_id": 0, "task": _task(smiles)}


def _canonical():
    path = str(REPO / "perturbation_generator")
    if path not in sys.path:
        sys.path.insert(0, path)
    from nmr_predictor import _canonical as canonical

    return canonical


def _service(payload, *, status=200, error=None, parsed=True) -> dict:
    raw = json.dumps(payload).encode("utf-8") if payload is not None else b""
    return {
        "http_status": status,
        "error_name": error,
        "parsed": parsed,
        "payload": payload,
        "raw": raw,
    }


def _good_payload(smiles: str = "CCO") -> dict:
    return {
        "atoms_shift": [57.8, 1.2],
        "smiles_with_atom_order": smiles,
        "C_groups": [[1]],
        "H_groups": [[2]],
    }


def test_fixed_selection_matches_the_approved_identities_and_subset_binding(tmp_path: Path):
    config = load_approved_config(CONFIG)
    rows, errors = read_jsonl_strict(SOURCE)
    assert errors == []
    selected = select_rows(rows, domain=DOMAIN, n=16)
    assert verify_selection(selected, config) == []
    assert ordered_id_sha256([row["record_id"] for row in selected]) == config["selection"]["ordered_record_ids_sha256"]
    assert [row["pair_id"] for row in selected] == [row["pair_id"] for row in config["selection"]["expected_records"]]
    assert [row["worker_slot"] for row in selected] == [rank % 8 for rank in range(16)]
    before = set(sys.modules)
    prepared = prepare(CONFIG, tmp_path / "smoke")
    assert prepared["model_loaded"] is False
    assert prepared["predictor_called"] is False
    assert "torch" not in set(sys.modules) - before
    preview = json.loads((tmp_path / "smoke" / "worker_envelopes_preview.json").read_text(encoding="utf-8"))
    blob = json.dumps(preview)
    for forbidden in ("gold_label", "parent_gt_smiles", "selection_rank", "search-dev"):
        assert forbidden not in blob
    raw_inputs = (tmp_path / "smoke" / "model_inputs.jsonl").read_text(encoding="utf-8")
    assert "gold_label" not in raw_inputs
    assert "parent_gt_smiles" not in raw_inputs
    manifest = json.loads((tmp_path / "smoke" / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_id"] == "step_03b.smoke.v1"
    assert len(manifest["records"]) == 16
    assert {row["record_id"] for row in manifest["records"]} == {row["record_id"] for row in selected}


def test_bad_cache_responses_block_start_and_frozen_coverage_makes_no_request(tmp_path: Path):
    canonical = _canonical()
    row = _row("rec")
    calls = {"n": 0}

    def conflict(smiles, _timeout):
        calls["n"] += 1
        return _service(_good_payload("CCC"))

    clock = RunClock(30)
    filled = fill_selected_cache([row], {}, conflict, clock=clock, canonical=canonical, out_dir=tmp_path / "conflict")
    assert filled["ready"] is False
    assert calls["n"] == 1
    assert filled["network_requests"] == 1

    calls["n"] = 0

    def timeout_then_stop(smiles, _timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return _service(None, status=None, error="TimeoutError", parsed=False)
        return _service(_good_payload(smiles))

    retried = fill_selected_cache([row], {}, timeout_then_stop, clock=RunClock(30), canonical=canonical, out_dir=tmp_path / "retry")
    assert retried["ready"] is True
    assert calls["n"] == 2
    assert retry_allowed(attempts_already_used=1, http_status=503, error_name="TimeoutError", identity_conflict=False, parsed=False, peak_status=None) is False
    assert retry_allowed(attempts_already_used=0, http_status=503, error_name="HTTPError", identity_conflict=False, parsed=True, peak_status="invalid_format") is True
    calls["n"] = 0

    def busy_then_ok(smiles, _timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return _service({"error": "busy"}, status=503, error="HTTPError", parsed=True)
        return _service(_good_payload(smiles))

    recovered = fill_selected_cache([row], {}, busy_then_ok, clock=RunClock(30), canonical=canonical, out_dir=tmp_path / "busy")
    assert recovered["ready"] is True
    assert calls["n"] == 2

    def invalid(smiles, _timeout):
        calls["n"] += 1
        return _service({"atoms_shift": [], "smiles_with_atom_order": smiles, "C_groups": [], "H_groups": []})

    calls["n"] = 0
    bad = fill_selected_cache([row], {}, invalid, clock=RunClock(30), canonical=canonical, out_dir=tmp_path / "invalid")
    assert bad["ready"] is False
    assert calls["n"] == 1
    decision = publication_decision(
        expected=1,
        terminals=[],
        unscheduled=[],
        integrity=False,
        unclassified=False,
        load_failed=False,
        cache_ready=False,
        asset_ok=True,
    )
    assert decision["status"] == "cache_not_ready"
    assert decision["score_published"] is False
    coverage = cache_coverage([row], {}, canonical)
    assert coverage["ready"] is False
    assert coverage["network_requests"] == 0
    binding = execution_binding("real")
    assert binding["allow_remote_predict"] is False
    assert binding["model_loaded"] is False


def test_real_and_synthetic_bindings_and_worker_merge(tmp_path: Path):
    assert execution_binding("synthetic")["synthetic"] is True
    assert execution_binding("synthetic")["model_loaded"] is False
    refused = execution_binding("real", scripts={"rec": ["answer"]})
    assert refused["accepted"] is False
    assert refused["model_loaded"] is False
    assert model_loaded_from_evidence([{"model_loaded": True}]) is False
    evidence = [{
        "model_loaded": True,
        "backend": "real",
        "weights_path": "/weights",
        "device_uuid": f"GPU-{index}",
        "generation_parameters": {"do_sample": False},
    } for index in range(8)]
    assert model_loaded_from_evidence(evidence) is True
    config = load_approved_config(CONFIG)
    rows = []
    for item in reversed(config["selection"]["expected_records"]):
        rows.append({
            "pair_id": item["pair_id"],
            "_pair_id": item["pair_id"],
            "record_id": item["record_id"],
            "run_id": "step03b-test",
            "_harness_run_id": "step03b-test",
            "answer": "Yes.",
        })
    merged = merge_prediction_rows(rows)
    assert [row["pair_id"] for row in merged] == sorted(item["pair_id"] for item in config["selection"]["expected_records"])
    assert len({row["record_id"] for row in merged}) == 16
    envelope = job_envelope({
        "pair_id": 1055,
        "record_id": config["selection"]["expected_records"][0]["record_id"],
        "task": _task(),
        "gold_label": 1,
        "parent_gt_smiles": "CCO",
        "selection_rank": 0,
    }, "step03b-test")
    assert "gold_label" not in envelope
    assert "selection_rank" not in envelope
    assert envelope["task"]["candidate_smiles"] == "CCO"


def test_item_wait_returns_when_the_result_file_appears_and_leaves_the_process_alive(tmp_path: Path):
    result_path = tmp_path / "result_0.json"
    process = subprocess.Popen(
        [PYTHON, "-B", "-c", "import pathlib, time; pathlib.Path(%r).write_text('{\"ok\": true}\\n'); time.sleep(30)" % str(result_path)],
        start_new_session=True,
    )
    started = time.monotonic()
    try:
        outcome = wait_for_item_result(process, result_path, 5)
        assert outcome["reason"] == "result"
        assert process.poll() is None
        assert time.monotonic() - started < 2
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def test_process_timeout_kills_the_worker_and_unscheduled_rows_stay_missing():
    process = subprocess.Popen(
        [PYTHON, "-B", "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    outcome = enforce_item_timeout(process, 0.4)
    assert outcome["terminated"] is True
    assert process.poll() is not None
    retained = retain_started(
        [{"record_id": "started"}, {"record_id": "waiting"}],
        {"started"},
    )
    assert retained["unscheduled"] == ["waiting"]
    assert retained["fabricated_timeouts"] == []
    decision = publication_decision(
        expected=2,
        terminals=[{"record_id": "started", "fail_reason": "timeout"}],
        unscheduled=["waiting"],
        integrity=False,
        unclassified=False,
        load_failed=False,
        cache_ready=True,
        asset_ok=True,
    )
    assert decision["score_published"] is False
    assert decision["status"] == "incomplete_deadline"
    failed = publication_decision(
        expected=2,
        terminals=[],
        unscheduled=[],
        integrity=True,
        unclassified=False,
        load_failed=True,
        cache_ready=True,
        asset_ok=True,
    )
    assert failed["status"] == "runtime_failed"
    assert failed["score_published"] is False


def test_observation_hash_comes_from_the_message_that_is_sent():
    task = _task()
    first = observation_sha256(task)
    changed = _task()
    changed["c_nmr_peaks"] = [{"delta (ppm)": 58.0}]
    assert observation_sha256(changed) != first
    supplied = dict(task)
    supplied["observed_task_sha256"] = "0" * 64
    assert observation_sha256(supplied) == first


def test_run_refuses_a_directory_that_already_started(tmp_path: Path):
    directory = tmp_path / "empty"
    directory.mkdir()
    assert run(CONFIG, directory) == 2
    (directory / "run_started.json").write_text("{}\n", encoding="utf-8")
    assert run(CONFIG, directory) == 2
