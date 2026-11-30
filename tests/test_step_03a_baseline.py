"""CPU checks for the step 03A four-tool baseline harness.

Expectations that restate the frozen development set are computed here from
the frozen files and RDKit. They are not copied out of audit_addendum().
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsi"))

from step_02a_fingerprints import structure_keys  # noqa: E402

from step_03a_baseline import (  # noqa: E402
    FROZEN_DIR,
    changed_task_is_rejected,
    file_sha256,
    preflight,
    run_profile_case,
)
from step_03a_profile import (  # noqa: E402
    HISTORICAL_SYSTEM_SHA256,
    PRODUCTION_TOOL_NAMES,
    TOOL_NAMES,
    sha256_bytes,
)

PYTHON = "/fs_mol/cxq/conda_env/JPsft/bin/python"
CLI = REPO / "scripts" / "rsi" / "step_03a_prepare_baseline.py"
ENV = os.environ.copy()
ENV["PYTHONDONTWRITEBYTECODE"] = "1"
ENV["CUDA_VISIBLE_DEVICES"] = ""


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, "-B", str(CLI), *args],
        cwd=REPO,
        env=ENV,
        text=True,
        capture_output=True,
    )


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


def test_help_names_the_gpu_boundary():
    completed = _run(["--help"])
    assert completed.returncode == 0
    text = completed.stdout
    assert "GPU" in text
    assert "dry-run" in text
    assert "future-run" in text
    assert "do not load a model" in text


def test_four_tool_profile_refuses_the_fifth_tool():
    case = {"task": _task()}
    result = run_profile_case(case, [
        '<tool_call>{"name": "count_atoms", "arguments": {"element": "C"}}</tool_call>',
        '<answer>{"final_answer": "Yes", "confidence": 0.5, "key_evidence": "count"}</answer>',
    ])
    names = [item["function"]["name"] for item in result["tokenizer"].seen_tools[0]]
    assert names == list(TOOL_NAMES)
    assert "peak_assignment" not in names
    system = result["tools"]["count_atoms"].raw_prompts[0][0]["content"]
    assert sha256_bytes(system) == HISTORICAL_SYSTEM_SHA256
    assert result["tools"]["count_atoms"].executed == 1
    assert result["tokenizer"].synthetic is True
    assert result["generated_tokens"] is None
    assert result["tool_cache_hits"] is None

    from step_03a_baseline import _import_agent

    agent = _import_agent()
    assert [item["function"]["name"] for item in agent.schemas_for_names()] == list(PRODUCTION_TOOL_NAMES)

    refused = {name: result["tools"][name].__class__(name) for name in TOOL_NAMES}
    refused["peak_assignment"] = result["tools"]["count_atoms"].__class__("peak_assignment")
    try:
        run_profile_case(case, ['<tool_call>{"name": "peak_assignment", "arguments": {}}</tool_call>'], tools=refused)
    except agent.ProfileRejected:
        pass
    else:
        raise AssertionError("fifth tool was accepted")
    assert refused["peak_assignment"].created == 0
    assert refused["peak_assignment"].executed == 0

    requested = run_profile_case(case, ['<tool_call>{"name": "peak_assignment", "arguments": {}}</tool_call>'])
    assert requested["fail_reason"] == "unknown_tool:peak_assignment"
    assert all(tool.executed == 0 for tool in requested["tools"].values())


def test_gold_and_path_do_not_change_the_model_task(tmp_path: Path):
    clean = {"task": _task()}
    dirty = {
        "task": _task(),
        "gold_label": 0,
        "negative_type": "neg/random",
        "path": "/tmp/should-not-be-seen",
    }
    dirty["task"] = {**dirty["task"], "gold_label": 1}
    script = ['<answer>{"final_answer": "No", "confidence": 0.5, "key_evidence": "count"}</answer>']
    first = run_profile_case(clean, script)
    second = run_profile_case(dirty, script)
    assert first["tokenizer"].seen_messages[0][1]["content"] == second["tokenizer"].seen_messages[0][1]["content"]
    assert first["tools"]["count_atoms"].raw_prompts[0] == second["tools"]["count_atoms"].raw_prompts[0]
    assert "gold_label" not in first["tokenizer"].seen_messages[0][1]["content"]
    assert "/tmp/should-not-be-seen" not in first["tokenizer"].seen_messages[0][1]["content"]

    from step_03a_baseline import _write_dataset

    records = [{"pair_id": 0, "record_id": "rec-0", "parent": "CCO", "candidate": "CCO", "gold": 1, "script": []}]
    bound = _write_dataset(tmp_path, records)
    errors = changed_task_is_rejected(bound["manifest"], tmp_path / "dataset_manifest.json")
    assert any(item["code"] == "dataset_hash_mismatch" for item in errors)


def test_cli_dry_run_merge_faults_and_invalid_text(tmp_path: Path):
    out = tmp_path / "ok"
    completed = _run(["dry-run", "--out", str(out)])
    assert completed.returncode == 0, completed.stderr
    predictions = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((out / "evaluation_report.json").read_text(encoding="utf-8"))
    assert predictions["predictions"][0]["pair_id"] == 0
    assert manifest["pair_to_record"]["0"]
    assert manifest["not_an_official_c0_run"] is True
    assert manifest["official_baseline_run"] is False
    assert manifest["c0_score"] is None
    assert predictions["official_c0_run"] is False
    shard = json.loads((out / "shards" / "shard_0.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert shard["pair_id"] == 2
    assert [row["pair_id"] for row in predictions["predictions"]] == [0, 1, 2]
    by_id = {row["record_id"]: row for row in report["rows"]}
    assert by_id["rec-0"]["pred_label"] == 1
    assert by_id["rec-2"]["prediction_status"] == "invalid"
    assert by_id["rec-2"]["pred_label"] is None
    prose = next(row for row in predictions["predictions"] if row["record_id"] == "rec-2")
    assert prose["answer"].endswith("Yes.")
    assert prose["answer"] != prose["reconstructed_answer"]
    assert "tokens" not in prose.get("cost", {})
    ready = _run(["readiness", "--run-dir", str(out)])
    assert ready.returncode == 0, ready.stdout

    for fault in ("duplicate", "missing", "cross-run", "pair-map", "config-hash"):
        fault_dir = tmp_path / fault
        failed = _run(["dry-run", "--out", str(fault_dir), "--fault", fault])
        assert failed.returncode != 0, fault

    copied = tmp_path / "copied"
    copied_run = _run(["dry-run", "--out", str(copied), "--fault", "copied-observed"])
    assert copied_run.returncode == 0
    copied_ready = _run(["readiness", "--run-dir", str(copied)])
    assert copied_ready.returncode != 0
    assert "observed_without_boundary" in copied_ready.stdout

    battery = tmp_path / "battery"
    battery_run = _run(["invalid-battery", "--out", str(battery)])
    assert battery_run.returncode == 0, battery_run.stderr
    battery_report = json.loads((battery / "evaluation_report.json").read_text(encoding="utf-8"))
    battery_predictions = json.loads((battery / "predictions.json").read_text(encoding="utf-8"))
    assert battery_report["integrity"]["status"] == "passed"
    reasons = {row["record_id"]: row["invalid_reason"] for row in battery_report["rows"]}
    assert list(reasons.values()) == [
        "multiple_answers",
        "duplicate_json_key",
        "multiple_answers",
        "parse_error",
        "unsupported_format",
    ]
    assert all(row["prediction_status"] == "invalid" for row in battery_report["rows"])
    for row in battery_predictions["predictions"]:
        assert row["answer"] != row["reconstructed_answer"]
        assert row["observed_task_sha256"] is None


def test_future_run_refuses_model_gate_and_test(tmp_path: Path):
    for split in ("gate-dev", "test", "test_2000"):
        completed = _run(["future-run", "--split", split, "--out", str(tmp_path / split)])
        assert completed.returncode != 0
        assert "refuses" in completed.stdout
        assert not list((tmp_path / split).glob("predictions.json"))
    planned = _run(["future-run", "--split", "search-dev"])
    assert planned.returncode == 0
    assert "plan only" in planned.stdout
    executed = _run(["future-run", "--split", "search-dev", "--execute", "--out", str(tmp_path / "execute")])
    assert executed.returncode != 0
    assert "does not load a model" in executed.stdout
    assert not list((tmp_path / "execute").glob("predictions.json"))


def _scaffold(token: str) -> tuple[str, str | None]:
    smiles = token.split("canonical:", 1)[1]
    keys = structure_keys(smiles)
    if keys.get("status") != "parsed":
        return "unparsed", None
    if keys.get("error"):
        return "failed", None
    if not keys.get("scaffold"):
        return "empty", None
    return "nonempty", keys["scaffold"]


def _tokens(split: str) -> tuple[set[str], set[str]]:
    parents, candidates = set(), set()
    path = FROZEN_DIR / split / "input_sidecars.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        parents.add(row["structure_token"])
        candidates.add(row["candidate_token"])
    return parents, candidates


def _spectrum(split: str) -> dict[str, set[str]]:
    raw, norm, shift = set(), set(), set()
    path = FROZEN_DIR / split / "source_records.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        raw.add(row["spectrum_raw_hash"])
        norm.add(row["spectrum_norm_hash"])
        shift.add(row["shift_sequence_hash"])
    return {"raw": raw, "normalized": norm, "shift": shift}


def test_audit_addendum_and_preflight_tamper(tmp_path: Path):
    search_parents, search_candidates = _tokens("search-dev")
    gate_parents, gate_candidates = _tokens("gate-dev")

    def views(tokens: set[str]) -> dict[str, set[str] | int]:
        nonempty, with_none = set(), set()
        empty = failed = 0
        for token in tokens:
            kind, scaffold = _scaffold(token)
            if kind == "nonempty":
                nonempty.add(scaffold)
                with_none.add(scaffold)
            else:
                with_none.add(None)
                empty += kind == "empty"
                failed += kind == "failed"
        return {"nonempty": nonempty, "with_none": with_none, "empty": empty, "failed": failed}

    search_source = views(search_parents)
    gate_source = views(gate_parents)
    search_union = views(search_parents | search_candidates)
    gate_union = views(gate_parents | gate_candidates)
    assert len(search_source["nonempty"] & gate_source["nonempty"]) == 36
    assert len(search_source["with_none"] & gate_source["with_none"]) == 37
    assert len(search_union["nonempty"] & gate_union["nonempty"]) == 171
    assert len(search_union["with_none"] & gate_union["with_none"]) == 172
    assert search_source["empty"] == 10 and search_source["failed"] == 0
    assert search_union["empty"] == 40 and search_union["failed"] == 2
    assert gate_source["empty"] == 7 and gate_source["failed"] == 0
    assert gate_union["empty"] == 39 and gate_union["failed"] == 0

    search_spectrum = _spectrum("search-dev")
    gate_spectrum = _spectrum("gate-dev")
    for name in ("raw", "normalized", "shift"):
        assert len(search_spectrum[name]) == 500
        assert len(gate_spectrum[name]) == 500
        assert len(search_spectrum[name] & gate_spectrum[name]) == 0

    out = tmp_path / "audit"
    completed = _run(["audit", "--out", str(out)])
    assert completed.returncode == 0, completed.stderr
    addendum = json.loads((out / "audit_addendum.json").read_text(encoding="utf-8"))
    assert addendum["rpt1"]["source_nonempty_intersection"] == 36
    assert addendum["rpt1"]["source_intersection_including_shared_none"] == 37
    assert addendum["rpt1"]["candidate_union_nonempty_intersection"] == 171
    assert addendum["rpt1"]["candidate_union_intersection_including_shared_none"] == 172
    assert addendum["rpt1"]["per_split"]["search-dev"]["candidate_union"]["computation_failures"] == 2
    assert addendum["rpt1"]["per_split"]["search-dev"]["source"]["empty_scaffolds"] == 10
    families = addendum["rpt2"]["families"]
    assert families["raw"]["cross_split_intersection"] == 0
    assert families["normalized"]["cross_split_intersection"] == 0
    assert families["projected"]["cross_split_intersection"] == 0
    assert families["shift"]["cross_split_intersection"] == 0
    assert families["raw"]["search_dev_distinct"] == 500
    assert addendum["rpt2"]["prior_field_actually_stores"] == "spectrum_norm_hash"
    prior = json.loads((FROZEN_DIR / "split_audit.json").read_text(encoding="utf-8"))
    assert prior["scaffold_intersection"] == 37
    assert addendum["frozen_files_modified"] is False

    before = (FROZEN_DIR / "ownership.jsonl").stat().st_mtime
    report = preflight()
    assert report["ok"], report["errors"][:5]
    assert report["logical_data_sha256"]
    assert report["pair_id_zero"] == {"search-dev": True, "gate-dev": True}
    assert (FROZEN_DIR / "ownership.jsonl").stat().st_mtime == before

    tampered = tmp_path / "tampered-ownership"
    tampered.mkdir()
    ownership = tampered / "ownership.jsonl"
    ownership.write_text('{"assignment":"search-dev","register":"valid_pool","structure_token":"canonical:C"}\n', encoding="utf-8")
    parts = json.loads((FROZEN_DIR / "logical_parts.json").read_text(encoding="utf-8"))
    assert file_sha256(ownership) != parts["ownership_file_sha256"]
    parts["ownership_file_sha256"] = file_sha256(FROZEN_DIR / "ownership.jsonl")
    (tampered / "logical_parts.json").write_text(json.dumps(parts), encoding="utf-8")
    (tampered / "dataset_protocol.json").write_text((FROZEN_DIR / "dataset_protocol.json").read_text(encoding="utf-8"), encoding="utf-8")
    (tampered / "effective_config.json").write_text((FROZEN_DIR / "effective_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    failed = preflight(tampered)
    assert failed["ok"] is False
    assert any(item["code"] == "ownership_file_hash" for item in failed["errors"])

    dataset = tmp_path / "tampered-dataset"
    dataset.mkdir()
    for name in ("logical_parts.json", "dataset_protocol.json", "effective_config.json", "ownership.jsonl"):
        os.symlink(FROZEN_DIR / name, dataset / name)
    os.symlink(FROZEN_DIR / "gate-dev", dataset / "gate-dev")
    os.symlink(FROZEN_DIR / "search-dev", dataset / "search-dev")
    original = file_sha256
    calls = {"dataset": 0}

    def wrapped(path):
        text_path = Path(path)
        if text_path.name == "dataset_manifest.json" and "search-dev" in text_path.parts:
            calls["dataset"] += 1
            return "0" * 64
        return original(text_path)

    import step_03a_baseline as baseline

    baseline.file_sha256 = wrapped
    try:
        dataset_report = preflight(dataset)
    finally:
        baseline.file_sha256 = original
    assert calls["dataset"] >= 1
    assert dataset_report["ok"] is False
    assert any(item["code"] == "split_file_hash" for item in dataset_report["errors"])
