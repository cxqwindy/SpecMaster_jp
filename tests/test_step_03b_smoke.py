"""CPU checks for the step 03B smoke entry. These tests do not load A0 or call a predictor."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsi"))

from matching_evaluator import (  # noqa: E402
    CONFIG_SCHEMA,
    DATASET_SCHEMA,
    EVALUATOR_VERSION,
    GOLD_SCHEMA,
    INVALID_POLICY,
    PRIMARY_METRIC,
    SOURCE_GROUP_ID,
    SOURCE_GROUP_VERSION,
    canonical_json,
    check_gold_sidecar,
    dump_json,
    load_config,
    loads_strict,
    prepare_dataset,
    source_group_for_parent,
)
from step_03a_baseline import ANSWER_NO, ANSWER_YES  # noqa: E402
from step_03a_execute import read_jsonl_strict  # noqa: E402
from step_03b_smoke import (  # noqa: E402
    DOMAIN,
    RunClock,
    _bounded_command,
    _run_workers,
    cache_coverage,
    classify_prediction,
    enforce_item_timeout,
    execution_binding,
    fill_selected_cache,
    generation_end_record,
    index_saved_responses,
    job_envelope,
    load_approved_config,
    merge_prediction_rows,
    model_loaded_from_evidence,
    observation_sha256,
    ordered_id_sha256,
    peaks_from_payload,
    prepare,
    publication_decision,
    recover_generation_evidence,
    retain_started,
    retry_allowed,
    run,
    select_rows,
    verify_selection,
    wait_for_item_result,
)

CONFIG = REPO / "docs" / "rsi" / "step_03b" / "run_config.json"
SOURCE = REPO / "rsi_runs" / "step_02b3_20261126T230922+0800" / "search-dev" / "model_inputs.jsonl"
OLD_RUN = REPO / "rsi_runs" / "step_03b_20261202T102654+0800"
PYTHON = "/fs_mol/cxq/conda_env/JPsft/bin/python"
FINAL_504 = {
    "CCCN(C(=O)c1ccc(F)cc1)c1cc(-c2ccccc2)ccn1",
    "COc1ccc(C(=O)NCCCC(C)c2cc(C)c3ccccc3n2)cc1",
    "C=C1N(S(=O)(=O)c2ccc(C)cc2)c2ccccc2C1(C)NCc1ccccc1",
    "C=CCOC(=O)Cc1cc(N2CCCC2)ccc1C",
    "Cc1ccccc1[P@@](=O)(Nc1cccc2cccnc12)c1c(C)cccc1OC(=O)c1ccc2ccccc2c1",
    "C#CC(=C)c1ccc(SC)cc1",
}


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


class _Decoder:
    def decode(self, ids, skip_special_tokens=False):
        return "raw-" + ",".join(str(item) for item in ids)


def _gpus() -> list[dict[str, str]]:
    return [
        {"index": str(index), "uuid": f"GPU-{index}", "name": "cpu", "memory_total": "0 MiB", "memory_used": "0 MiB"}
        for index in range(8)
    ]


def _worker_config() -> dict:
    return {
        "budgets": {"per_item_seconds": 30, "whole_run_seconds": 60},
        "gpu": {"model_load_concurrency": 2},
        "model": {"generation": {"do_sample": False, "max_new_tokens": 1024, "repetition_penalty": 1.05}},
    }


def _ordered_rows() -> list[dict]:
    rows = []
    for rank in range(16):
        rows.append({
            "record_id": f"rec-{rank}",
            "pair_id": rank,
            "selection_rank": rank,
            "worker_slot": rank % 8,
            "task": _task("CCO"),
        })
    return rows


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _reap(pids: list[int]) -> None:
    for pid in pids:
        cmdline = Path(f"/proc/{pid}/cmdline")
        if not cmdline.exists():
            continue
        text = cmdline.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        if "sleeper.py" not in text and "cpu_worker.py" not in text and "time.sleep" not in text:
            continue
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


SLEEPER = """
import json, sys, time
from pathlib import Path
slot = Path(sys.argv[1])
device = sys.argv[2]
mode = sys.argv[3]
if mode != "no-ready":
    slot.joinpath("ready.json").write_text(json.dumps({
        "model_loaded": True,
        "backend": "real",
        "weights_path": "/cpu-injection",
        "device_uuid": device,
        "generation_parameters": {"do_sample": False},
    }), encoding="utf-8")
if mode != "events":
    time.sleep(30)
    raise SystemExit(0)
deadline = time.time() + 20
seen = set()
while time.time() < deadline:
    for assign in sorted(slot.glob("assign_*.json")):
        if assign.name in seen:
            continue
        seen.add(assign.name)
        rank = assign.name.split("_", 1)[1].split(".", 1)[0]
        events = slot / ("events_%s.jsonl" % rank)
        events.write_text(
            json.dumps({"stage": "model_generate_start"}) + "\\n"
            + json.dumps({"stage": "model_generate_end", "new_tokens": 3, "raw_assistant_text": "kept-after-kill"}) + "\\n"
            + json.dumps({"stage": "tool_execute_start", "name": "count_atoms", "arguments": {"smiles": "C"}}) + "\\n"
            + json.dumps({"stage": "tool_execute_end", "name": "count_atoms", "response_text": "1"}) + "\\n"
            + json.dumps({"stage": "model_generate_start"}) + "\\n",
            encoding="utf-8",
        )
    time.sleep(0.05)
"""


def _spawn_factory(script: Path, mode: str, clock: RunClock | None = None):
    calls = {"n": 0, "pids": []}

    def spawn(slot_dir, gpu):
        calls["n"] += 1
        if mode == "raise" and calls["n"] == 3:
            raise RuntimeError("injected")
        process = subprocess.Popen(
            [PYTHON, "-B", str(script), str(slot_dir), gpu["uuid"], "events" if mode == "events" else mode],
            start_new_session=True,
        )
        calls["pids"].append(process.pid)
        if mode == "expire-after-two" and calls["n"] == 2 and clock is not None:
            ready_path = Path(slot_dir) / "ready.json"
            deadline = time.time() + 5
            while time.time() < deadline and not ready_path.is_file():
                time.sleep(0.02)
            clock.seconds = 0
        return process

    return spawn, calls


def test_generation_text_is_recorded_when_generation_returns(tmp_path: Path):
    record = generation_end_record(_Decoder(), [7, 8, 9], 4)
    assert record["raw_assistant_text"] == "raw-7,8,9"
    assert record["new_tokens"] == 3
    events = tmp_path / "events_0.jsonl"
    events.write_text(
        json.dumps({"stage": "model_generate_start"}) + "\n"
        + json.dumps({"stage": "model_generate_end", "new_tokens": 3, "raw_assistant_text": "kept-after-kill"}) + "\n"
        + json.dumps({"stage": "model_generate_start"}) + "\n",
        encoding="utf-8",
    )
    evidence = recover_generation_evidence(events)
    assert evidence["raw_assistant_texts"] == ["kept-after-kill"]
    assert evidence["tokens"] is None


def test_worker_lifecycle_cleans_every_deadline_and_exception(tmp_path: Path):
    script = tmp_path / "sleeper.py"
    script.write_text(SLEEPER, encoding="utf-8")
    config = _worker_config()
    ordered = _ordered_rows()
    status = {"status": "running", "score_published": False, "smoke_complete": False}
    cache = {"sha256": "ab" * 32}

    clock = RunClock(5)
    clock.seconds = 0
    spawn, calls = _spawn_factory(script, "ready-sleep", clock)
    try:
        code = _run_workers(config, tmp_path / "before", clock, status, ordered, _gpus(), cache, spawn)
        assert code == 2
        assert calls["n"] == 0
        assert json.loads((tmp_path / "before" / "status.json").read_text())["reason"] == "before_load"
        retained = json.loads((tmp_path / "before" / "unscheduled.json").read_text())
        assert retained["fabricated_timeouts"] == []
        assert len(retained["unscheduled"]) == 16
        lifecycle = json.loads((tmp_path / "before" / "worker_lifecycle.json").read_text())
        assert lifecycle["created_pids"] == []
        assert lifecycle["budget_extended"] is False
        assert lifecycle["monotonic_end"] >= lifecycle["monotonic_start"]
    finally:
        _reap(calls["pids"])

    clock = RunClock(1.0)
    spawn, calls = _spawn_factory(script, "no-ready", clock)
    try:
        started = time.monotonic()
        code = _run_workers(config, tmp_path / "loading", clock, dict(status), ordered, _gpus(), cache, spawn)
        assert code == 2
        assert time.monotonic() - started < 5
        body = json.loads((tmp_path / "loading" / "status.json").read_text())
        assert body["reason"] == "during_load"
        assert body["run_executed"] is False
        assert body["score_published"] is False
        retained = json.loads((tmp_path / "loading" / "unscheduled.json").read_text())
        assert retained["fabricated_timeouts"] == []
        assert len(retained["unscheduled"]) == 16
        assert calls["n"] == 2
        assert all(not _alive(pid) for pid in calls["pids"])
    finally:
        _reap(calls["pids"])

    clock = RunClock(30)
    spawn, calls = _spawn_factory(script, "expire-after-two", clock)
    try:
        code = _run_workers(config, tmp_path / "partial", clock, dict(status), ordered, _gpus(), cache, spawn)
        assert code == 2
        body = json.loads((tmp_path / "partial" / "status.json").read_text())
        assert body["reason"] == "after_partial_ready"
        assert body["score_published"] is False
        ready = json.loads((tmp_path / "partial" / "worker_ready.json").read_text())
        assert ready["slots_created"] == [0, 1]
        assert len(calls["pids"]) == 2
        assert all(not _alive(pid) for pid in calls["pids"])
        retained = json.loads((tmp_path / "partial" / "unscheduled.json").read_text())
        assert len(retained["unscheduled"]) == 16
        assert retained["fabricated_timeouts"] == []
    finally:
        _reap(calls["pids"])

    clock = RunClock(3)
    spawn, calls = _spawn_factory(script, "events", clock)
    try:
        code = _run_workers(config, tmp_path / "infer", clock, dict(status), ordered, _gpus(), cache, spawn)
        assert code == 2
        body = json.loads((tmp_path / "infer" / "status.json").read_text())
        assert body["status"] == "incomplete_deadline"
        assert body["score_published"] is False
        assert body["smoke_complete"] is False
        lifecycle = json.loads((tmp_path / "infer" / "worker_lifecycle.json").read_text())
        assert lifecycle["deadline_reason"] == "during_inference"
        assert lifecycle["budget_extended"] is False
        assert isinstance(lifecycle["cleanup_overrun_seconds"], float)
        assert len(calls["pids"]) == 8
        assert all(not _alive(pid) for pid in calls["pids"])
        retained = json.loads((tmp_path / "infer" / "unscheduled.json").read_text())
        assert retained["fabricated_timeouts"] == []
        assert len(retained["unscheduled"]) == 8
        found_text = False
        for record_id in retained["started"]:
            result = json.loads((tmp_path / "infer" / "items" / record_id / "result.json").read_text())
            assert result["fail_reason"] == "timeout"
            assert result["tokens"] is None
            if result.get("raw_assistant_texts") == ["kept-after-kill"]:
                found_text = True
        assert found_text
        for record_id in retained["unscheduled"]:
            assert not (tmp_path / "infer" / "items" / record_id / "result.json").exists()
    finally:
        _reap(calls["pids"])

    clock = RunClock(30)
    spawn, calls = _spawn_factory(script, "raise", clock)
    try:
        code = _run_workers(config, tmp_path / "boom", clock, dict(status), ordered, _gpus(), cache, spawn)
        assert code == 2
        body = json.loads((tmp_path / "boom" / "status.json").read_text())
        assert body["status"] == "runtime_failed"
        assert "injected" in body["error"]
        assert body["score_published"] is False
        assert len(calls["pids"]) == 2
        assert all(not _alive(pid) for pid in calls["pids"])
        lifecycle = json.loads((tmp_path / "boom" / "worker_lifecycle.json").read_text())
        assert lifecycle["deadline_reason"] == "exception"
    finally:
        _reap(calls["pids"])


def test_cache_budget_does_not_wait_for_a_blocking_call(tmp_path: Path):
    started = time.monotonic()
    outcome = _bounded_command([PYTHON, "-B", "-c", "import time; time.sleep(30)"], 0.3)
    assert outcome["killed"] is True
    assert outcome["elapsed_seconds"] < 2
    assert outcome["returncode"] is not None
    assert not _alive(outcome["pid"])
    assert time.monotonic() - started < 2

    def slow(smiles, _timeout):
        time.sleep(30)
        return _service(_good_payload(smiles))

    started = time.monotonic()
    filled = fill_selected_cache(
        [_row("rec")],
        {},
        slow,
        clock=RunClock(0.4),
        canonical=_canonical(),
        out_dir=tmp_path / "slow",
    )
    assert time.monotonic() - started < 2
    assert filled["ready"] is False
    assert filled["deadline_exceeded"] is True
    assert filled["cache"] == {}


def test_bad_peak_containers_do_not_become_cache_entries(tmp_path: Path):
    canonical = _canonical()
    carbon = _row("carbon", "CCO")
    carbon["task"] = _task("CCO", hydrogen=False)
    calls = {"n": 0, "model": 0}

    def bad_container(smiles, _timeout):
        calls["n"] += 1
        return _service({"ok": True, "c_peaks": [57.8], "h_peaks": {}})

    filled = fill_selected_cache([carbon], {}, bad_container, clock=RunClock(10), canonical=canonical, out_dir=tmp_path / "dict")
    assert filled["ready"] is False
    assert filled["cache"] == {}
    assert calls["n"] == 1
    assert calls["model"] == 0
    assert classify_prediction(peaks_from_payload({"ok": True, "c_peaks": [57.8], "h_peaks": {}}), carbon["task"]) == "invalid_format"

    def bad_bool(smiles, _timeout):
        calls["n"] += 1
        payload = _good_payload(smiles)
        payload["atoms_shift"] = [True, 1.2]
        return _service(payload)

    calls["n"] = 0
    rejected = fill_selected_cache([_row("bool")], {}, bad_bool, clock=RunClock(10), canonical=canonical, out_dir=tmp_path / "bool")
    assert rejected["ready"] is False
    assert calls["n"] == 1

    def bad_number(smiles, _timeout):
        calls["n"] += 1
        payload = _good_payload(smiles)
        payload["atoms_shift"] = [float("nan"), 1.2]
        return _service(payload)

    calls["n"] = 0
    nonfinite = fill_selected_cache([_row("nan")], {}, bad_number, clock=RunClock(10), canonical=canonical, out_dir=tmp_path / "nan")
    assert nonfinite["ready"] is False
    assert calls["n"] == 1

    def bad_index(smiles, _timeout):
        calls["n"] += 1
        payload = _good_payload(smiles)
        payload["C_groups"] = [[True]]
        return _service(payload)

    calls["n"] = 0
    indexed = fill_selected_cache([_row("index")], {}, bad_index, clock=RunClock(10), canonical=canonical, out_dir=tmp_path / "index")
    assert indexed["ready"] is False
    assert calls["n"] == 1

    def missing_hydrogen(smiles, _timeout):
        calls["n"] += 1
        return _service({"ok": True, "c_peaks": [57.8]})

    calls["n"] = 0
    gap = fill_selected_cache([_row("gap")], {}, missing_hydrogen, clock=RunClock(10), canonical=canonical, out_dir=tmp_path / "gap")
    assert gap["ready"] is False
    assert gap["failures"][0]["peak_status"] == "nucleus_gap"

    def conflict(smiles, _timeout):
        calls["n"] += 1
        return _service(_good_payload("CCC"))

    calls["n"] = 0
    mismatched = fill_selected_cache([_row("id")], {}, conflict, clock=RunClock(10), canonical=canonical, out_dir=tmp_path / "id")
    assert mismatched["ready"] is False
    assert mismatched["cache"] == {}
    assert calls["n"] == 1

    def normal(smiles, _timeout):
        calls["n"] += 1
        return _service(_good_payload(smiles))

    calls["n"] = 0
    ready = fill_selected_cache([_row("ok")], {}, normal, clock=RunClock(10), canonical=canonical, out_dir=tmp_path / "ok")
    assert ready["ready"] is True
    assert calls["n"] == 1
    assert calls["model"] == 0


def _rewrite_json(path: Path, mutate) -> None:
    document = loads_strict(path.read_text(encoding="utf-8"))
    mutate(document)
    dump_json(path, document)


def _rewrite_inputs(path: Path, mutate) -> None:
    rows = [loads_strict(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    mutate(rows)
    path.write_text("\n".join(canonical_json(row) for row in rows) + "\n", encoding="utf-8")


def test_run_binding_rejects_tampering_before_any_request(tmp_path: Path, monkeypatch):
    import step_03b_smoke as smoke

    monkeypatch.setattr(smoke, "_registered_clean", lambda: [])
    calls = {"asset": 0, "fill": 0, "workers": 0}

    def asset(*_args, **_kwargs):
        calls["asset"] += 1
        return {"ok": False, "files": []}

    def fill(*_args, **_kwargs):
        calls["fill"] += 1
        raise AssertionError("predictor entered")

    def workers(*_args, **_kwargs):
        calls["workers"] += 1
        raise AssertionError("model entered")

    monkeypatch.setattr(smoke, "_asset_preflight", asset)
    monkeypatch.setattr(smoke, "fill_selected_cache", fill)
    monkeypatch.setattr(smoke, "_run_workers", workers)
    base = tmp_path / "base"
    prepare(CONFIG, base)

    legal = tmp_path / "legal"
    shutil.copytree(base, legal)
    assert run(CONFIG, legal) == 2
    assert json.loads((legal / "binding_report.json").read_text())["ok"] is True
    assert calls == {"asset": 1, "fill": 0, "workers": 0}
    legal_status = json.loads((legal / "status.json").read_text())
    assert legal_status["status"] == "runtime_failed"
    assert legal_status["smoke_complete"] is False
    assert legal_status["score_published"] is not True

    def expect_integrity(directory: Path) -> None:
        before = dict(calls)
        assert run(CONFIG, directory) == 2
        assert calls == before
        status = json.loads((directory / "status.json").read_text())
        assert status["status"] == "incomplete_integrity"
        assert status["score_published"] is False
        assert status["smoke_complete"] is False
        summary = json.loads((directory / "smoke_summary.json").read_text())
        assert summary["status"] == "incomplete_integrity"
        assert summary["smoke_complete"] is False
        assert json.loads((directory / "binding_report.json").read_text())["ok"] is False
        assert not (directory / "evaluation_report.json").exists()

    candidate = tmp_path / "candidate"
    shutil.copytree(base, candidate)

    def change_candidate(rows):
        rows[0]["task"]["candidate_smiles"] = "C#N"

    _rewrite_inputs(candidate / "model_inputs.jsonl", change_candidate)
    expect_integrity(candidate)

    identity = tmp_path / "identity"
    shutil.copytree(base, identity)

    def change_pair(rows):
        rows[0]["pair_id"] = 999999

    _rewrite_inputs(identity / "model_inputs.jsonl", change_pair)
    expect_integrity(identity)

    mapping = tmp_path / "mapping"
    shutil.copytree(base, mapping)

    def change_slot(document):
        document["records"][0]["worker_slot"] = 7 if document["records"][0]["worker_slot"] != 7 else 6

    _rewrite_json(mapping / "selection.json", change_slot)
    expect_integrity(mapping)

    dataset = tmp_path / "dataset"
    shutil.copytree(base, dataset)

    def change_peak(document):
        document["records"][0]["task"]["c_nmr_peaks"][0]["delta (ppm)"] = 1.0

    _rewrite_json(dataset / "dataset_manifest.json", change_peak)
    expect_integrity(dataset)

    gold = tmp_path / "gold"
    shutil.copytree(base, gold)

    def change_label(document):
        document["records"][0]["gold_label"] = 0 if document["records"][0]["gold_label"] == 1 else 1

    _rewrite_json(gold / "gold_sidecar.json", change_label)
    expect_integrity(gold)

    config_dir = tmp_path / "config"
    shutil.copytree(base, config_dir)

    def change_metric(document):
        document["primary_metric"] = "not-a-metric"

    _rewrite_json(config_dir / "config.json", change_metric)
    expect_integrity(config_dir)

    copied = tmp_path / "run_config.json"
    shutil.copyfile(CONFIG, copied)
    budget = tmp_path / "budget"
    prepare(copied, budget)
    edited = loads_strict(copied.read_text(encoding="utf-8"))
    edited["budgets"]["per_item_seconds"] = 1
    copied.write_text(json.dumps(edited), encoding="utf-8")
    before = dict(calls)
    assert run(copied, budget) == 2
    assert calls == before
    assert json.loads((budget / "status.json").read_text())["status"] == "incomplete_integrity"
    assert json.loads((budget / "binding_report.json").read_text())["ok"] is False


def _cpu_bundle(directory: Path, *, one_class: bool) -> tuple[list[dict], dict[str, str]]:
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    answers = {}
    for index in range(16):
        parent = "CCO" if index % 2 == 0 else "CCCO"
        candidate = parent if index % 2 == 0 else "c1ccccc1"
        gold = 1 if one_class or index % 2 == 0 else 0
        record_id = f"rec-{index}"
        records.append({
            "record_id": record_id,
            "task": _task(candidate),
            "gold_label": gold,
            "source_group_id": source_group_for_parent(parent),
            "parent_gt_smiles": parent,
            "difficulty": None,
            "ambiguity": None,
        })
        answers[record_id] = ANSWER_YES if gold == 1 else ANSWER_NO
    manifest = {
        "schema_version": DATASET_SCHEMA,
        "dataset_id": "step03b.cpu.evaluator",
        "source_group_definition": {"id": SOURCE_GROUP_ID, "version": SOURCE_GROUP_VERSION},
        "records": records,
    }
    path = directory / "dataset_manifest.json"
    dump_json(path, manifest)
    prepared, errors = prepare_dataset(manifest, path, verify_hash=False)
    assert errors == [] and prepared is not None
    manifest["content_sha256"] = prepared["content_sha256"]
    for raw, stamped in zip(manifest["records"], prepared["records"]):
        raw["task_sha256"] = stamped["task_sha256"]
    dump_json(path, manifest)
    prepared, errors = prepare_dataset(manifest, path)
    assert errors == [] and prepared is not None
    gold = {
        "schema_version": GOLD_SCHEMA,
        "dataset_id": manifest["dataset_id"],
        "records": [
            {
                "record_id": row["record_id"],
                "gold_label": row["gold_label"],
                "source_group_id": row["source_group_id"],
                "parent_gt_smiles": row["parent_gt_smiles"],
            }
            for row in manifest["records"]
        ],
    }
    gold_sha, gold_errors = check_gold_sidecar(gold, prepared, verify_hash=False)
    assert gold_errors == [] and gold_sha is not None
    gold["content_sha256"] = gold_sha
    dump_json(directory / "gold_sidecar.json", gold)
    config = {
        "schema_version": CONFIG_SCHEMA,
        "evaluator_version": EVALUATOR_VERSION,
        "invalid_policy": INVALID_POLICY,
        "primary_metric": PRIMARY_METRIC,
        "promotion": {"enabled": False},
        "statistics": {"enabled": False},
        "example_status": "synthetic",
    }
    dump_json(directory / "config.json", config)
    parsed = load_config(config)
    dump_json(directory / "effective_config.json", {"dataset_content_sha256": prepared["content_sha256"]})
    ordered = []
    for index, row in enumerate(manifest["records"]):
        ordered.append({
            "record_id": row["record_id"],
            "pair_id": index,
            "selection_rank": index,
            "worker_slot": index % 8,
            "task": row["task"],
        })
    dump_json(directory / "answers.json", answers)
    return ordered, {"dataset": prepared["content_sha256"], "config": parsed["content_sha256"]}


CPU_WORKER = """
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[5])
from matching_evaluator import validate_task
slot = Path(sys.argv[1])
device = sys.argv[2]
mode = sys.argv[3]
answers = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
slot.joinpath("ready.json").write_text(json.dumps({
    "model_loaded": True,
    "backend": "real",
    "weights_path": "/cpu-injection",
    "device_uuid": device,
    "generation_parameters": {"do_sample": False},
}), encoding="utf-8")
handled = 0
deadline = time.time() + 40
while time.time() < deadline:
    assigns = sorted(slot.glob("assign_*.json"))
    progressed = False
    for assign in assigns:
        rank = assign.name.split("_", 1)[1].split(".", 1)[0]
        result_path = slot / ("result_%s.json" % rank)
        if result_path.exists():
            continue
        if mode == "missing" and handled >= 1:
            raise SystemExit(0)
        envelope = json.loads(assign.read_text(encoding="utf-8"))
        _normalized, digest, errors = validate_task(envelope["task"])
        if errors or not digest:
            raise SystemExit("task hash failed")
        observed = "0" * 64 if mode == "conflict" else digest
        payload = {
            "pair_id": envelope["pair_id"],
            "record_id": envelope["record_id"],
            "run_id": envelope["run_id"],
            "raw_final_text": answers[envelope["record_id"]],
            "fail_reason": None,
            "observed_task_sha256": observed,
            "integrity": False,
            "unclassified": False,
            "classified": True,
            "tokens": 3,
            "elapsed_seconds": 0.01,
        }
        temporary = result_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(result_path)
        handled += 1
        progressed = True
    if len(assigns) >= 2 and all((slot / ("result_%s.json" % assign.name.split("_", 1)[1].split(".", 1)[0])).exists() for assign in assigns):
        time.sleep(30)
    if not progressed:
        time.sleep(0.02)
"""


def _cpu_spawn(script: Path, answers: Path, mode: str):
    calls = {"n": 0, "pids": []}

    def spawn(slot_dir, gpu):
        calls["n"] += 1
        process = subprocess.Popen(
            [PYTHON, "-B", str(script), str(slot_dir), gpu["uuid"], mode, str(answers), str(REPO / "scripts" / "rsi")],
            start_new_session=True,
        )
        calls["pids"].append(process.pid)
        return process

    return spawn, calls


def _run_cpu_scheduler(directory: Path, ordered, mode: str, script: Path):
    spawn, calls = _cpu_spawn(script, directory / "answers.json", mode)
    status = {"status": "running", "score_published": False, "smoke_complete": False, "real_inference_ready": False}
    try:
        code = _run_workers(
            _worker_config(),
            directory,
            RunClock(45),
            status,
            ordered,
            _gpus(),
            {"sha256": "cd" * 32},
            spawn,
        )
        return code, calls
    finally:
        _reap(calls["pids"])


def test_evaluator_decides_whether_the_run_is_complete(tmp_path: Path, monkeypatch):
    import step_03b_smoke as smoke

    script = tmp_path / "cpu_worker.py"
    script.write_text(CPU_WORKER, encoding="utf-8")
    control_dir = tmp_path / "control"
    ordered, _hashes = _cpu_bundle(control_dir, one_class=False)
    code, calls = _run_cpu_scheduler(control_dir, ordered, "control", script)
    assert code == 0
    assert all(not _alive(pid) for pid in calls["pids"])
    status = json.loads((control_dir / "status.json").read_text())
    report = json.loads((control_dir / "evaluation_report.json").read_text())
    assert report["integrity"]["status"] == "passed"
    assert status["status"] == "prepared_pending_independent_review"
    assert status["smoke_complete"] is True
    assert status["score_published"] is True
    assert report["formal_primary_published"] is True
    summary = smoke.summarize(control_dir)
    assert summary["status"] == "prepared_pending_independent_review"
    assert summary["smoke_complete"] is True

    conflict_dir = tmp_path / "conflict"
    ordered, _hashes = _cpu_bundle(conflict_dir, one_class=False)
    code, _calls = _run_cpu_scheduler(conflict_dir, ordered, "conflict", script)
    assert code == 2
    status = json.loads((conflict_dir / "status.json").read_text())
    report = json.loads((conflict_dir / "evaluation_report.json").read_text())
    assert report["integrity"]["status"] == "failed"
    assert report["formal_primary_published"] is False
    assert status["status"] == "incomplete_integrity"
    assert status["score_published"] is False
    assert status["smoke_complete"] is False
    assert (conflict_dir / "predictions.json").is_file()
    summary = smoke.summarize(conflict_dir)
    assert summary["status"] == "incomplete_integrity"
    assert summary["smoke_complete"] is False

    missing_dir = tmp_path / "missing"
    ordered, _hashes = _cpu_bundle(missing_dir, one_class=False)
    code, _calls = _run_cpu_scheduler(missing_dir, ordered, "missing", script)
    assert code == 2
    status = json.loads((missing_dir / "status.json").read_text())
    assert status["smoke_complete"] is False
    assert status["score_published"] is False
    assert status["status"] != "prepared_pending_independent_review"
    assert not (missing_dir / "evaluation_report.json").exists()

    one_dir = tmp_path / "one-class"
    ordered, _hashes = _cpu_bundle(one_dir, one_class=True)
    code, _calls = _run_cpu_scheduler(one_dir, ordered, "control", script)
    assert code == 0
    status = json.loads((one_dir / "status.json").read_text())
    report = json.loads((one_dir / "evaluation_report.json").read_text())
    assert report["integrity"]["status"] == "passed"
    assert report["metrics_status"] == "missing_valid_class"
    assert report["primary_value"]["numerator"] is None
    assert status["smoke_complete"] is True
    assert status["status"] == "prepared_pending_independent_review"
    assert status["metrics_status"] == "missing_valid_class"

    wrong_dir = tmp_path / "wrong-config"
    ordered, _hashes = _cpu_bundle(wrong_dir, one_class=False)
    real_evaluate = smoke.evaluate_directory

    def corrupt(directory):
        run_manifest = loads_strict((Path(directory) / "run_manifest.json").read_text(encoding="utf-8"))
        run_manifest["config_sha256"] = "0" * 64
        dump_json(Path(directory) / "run_manifest.json", run_manifest)
        return real_evaluate(directory)

    monkeypatch.setattr(smoke, "evaluate_directory", corrupt)
    code, _calls = _run_cpu_scheduler(wrong_dir, ordered, "control", script)
    assert code == 2
    status = json.loads((wrong_dir / "status.json").read_text())
    report = json.loads((wrong_dir / "evaluation_report.json").read_text())
    assert report["integrity"]["status"] == "failed"
    assert status["status"] == "incomplete_integrity"
    assert status["score_published"] is False
    assert status["smoke_complete"] is False
    assert (wrong_dir / "predictions.json").is_file()

    silent_dir = tmp_path / "no-report"
    ordered, _hashes = _cpu_bundle(silent_dir, one_class=False)

    def silent(_directory):
        return 2

    monkeypatch.setattr(smoke, "evaluate_directory", silent)
    code, _calls = _run_cpu_scheduler(silent_dir, ordered, "control", script)
    assert code == 2
    status = json.loads((silent_dir / "status.json").read_text())
    assert status["status"] == "evaluation_failed"
    assert status["score_published"] is False
    assert status["smoke_complete"] is False
    assert not (silent_dir / "evaluation_report.json").exists()
    summary = smoke.summarize(silent_dir)
    assert summary["status"] == "evaluation_failed"
    assert summary["smoke_complete"] is False


def test_saved_success_responses_remain_reusable_without_a_new_request():
    indexed = index_saved_responses(OLD_RUN)
    assert indexed["requests_sent"] == 0
    assert indexed["frozen_complete_cache"] is False
    assert len(indexed["reusable_candidates"]) == 10
    assert set(indexed["unresolved_candidates"]) == FINAL_504
    assert all(item["sha_matches_record"] for item in indexed["responses"])
    assert all(item["client_sha_matches_approved"] for item in indexed["responses"] if item.get("reusable"))
