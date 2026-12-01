"""Shared model_inputs execution entry for the step 03A harness.

The CPU fixture and any later official batch both read this file. This module
does not load A0, call a predictor, or score the frozen development set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from matching_evaluator import canonical_json, dump_json, load_json, validate_task
from step_03a_identity import (
    InputIdentityError,
    require_pair_id,
    require_record_id,
    require_run_id,
    resolve_pair_id,
    resolve_record_id,
    resolve_run_id,
)


def _baseline():
    import step_03a_baseline as baseline

    return baseline


def write_model_inputs(directory: Path, records: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]) -> None:
    """Write the fixture inputs. Scripts stay outside the task and are not gold."""
    directory = Path(directory)
    by_id = {row["record_id"]: row for row in manifest["records"]}
    lines = []
    scripts = {}
    binding = {}
    for record in records:
        pair = require_pair_id(record["pair_id"])
        record_id = require_record_id(record["record_id"])
        stamped = by_id[record_id]
        payload = {"pair_id": pair, "record_id": record_id, "task": stamped["task"]}
        lines.append(canonical_json(payload))
        scripts[record_id] = list(record.get("script") or [])
        binding[str(pair)] = record_id
    (directory / "model_inputs.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    dump_json(directory / "fixture_scripts.json", {
        "purpose": "injected_backend_not_gold",
        "scripts": scripts,
    })
    dump_json(directory / "pair_binding.json", {"pair_to_record": binding})


def shard_groups(rows: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """Sort by global pair id, rotate the last row to the front, then split in half."""
    ordered = sorted(rows, key=lambda row: row["_resolved_pair_id"])
    if not ordered:
        return []
    rotated = [ordered[-1], *ordered[:-1]]
    mid = (len(rotated) + 1) // 2
    groups = [list(rotated[:mid])]
    if rotated[mid:]:
        groups.append(list(rotated[mid:]))
    return groups


def _read_jsonl(path: Path) -> list[Any]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _publication(directory: Path, *, written: bool, reason: str, errors: list[dict[str, str]]) -> None:
    dump_json(directory / "publication.json", {
        "predictions_written": written,
        "score_published": False,
        "reason": reason,
        "errors": errors,
    })


def _refuse(
    directory: Path,
    filename: str,
    reason: str,
    errors: list[dict[str, str]],
    traces: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    for name in ("predictions.json", "evaluation_report.json"):
        path = directory / name
        if path.exists():
            path.unlink()
    dump_json(directory / filename, {
        "predictions_written": False,
        "score_published": False,
        "errors": errors,
        "traces": traces or [],
    })
    _publication(directory, written=False, reason=reason, errors=errors)
    return {
        "predictions_written": False,
        "published": False,
        "score_published": False,
        "errors": errors,
        "exit": 2,
        "merged_pair_ids": [],
        "unscheduled": [],
    }


def _dataset_view(directory: Path, dataset: Mapping[str, Any] | None) -> dict[str, Any]:
    if dataset is not None:
        return dict(dataset)
    manifest = load_json(directory / "dataset_manifest.json")
    gold = load_json(directory / "gold_sidecar.json")
    from matching_evaluator import load_config

    config = load_config(load_json(directory / "config.json"))
    return {
        "dataset_id": manifest["dataset_id"],
        "prepared": {"content_sha256": manifest["content_sha256"]},
        "gold_sha256": gold["content_sha256"],
        "config": config,
        "manifest": manifest,
    }


def merge_prediction_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sort on the already-legal int. This does not call int()."""
    keyed = []
    for row in rows:
        pair, errors = resolve_pair_id(row)
        record, record_errors = resolve_record_id(row)
        errors = [*errors, *record_errors]
        if errors or pair is None or record is None:
            raise InputIdentityError(errors)
        keyed.append((pair, dict(row)))
    keyed.sort(key=lambda item: item[0])
    return [row for _pair, row in keyed]


def execute_model_inputs(
    directory: Path,
    *,
    run_id: str,
    scripts: Mapping[str, Sequence[str]] | None = None,
    dataset: Mapping[str, Any] | None = None,
    schedule: set[str] | None = None,
    tool_factory: Callable[[str], Mapping[str, Any]] | None = None,
    model_factory: Callable[[str], Any] | None = None,
    synthetic_only: bool = True,
) -> dict[str, Any]:
    """Read model_inputs.jsonl, validate identity, run scheduled rows, and merge shards."""
    directory = Path(directory)
    run = require_run_id(run_id)
    baseline = _baseline()
    view = _dataset_view(directory, dataset)
    manifest = view["manifest"]
    by_record = {row["record_id"]: row for row in manifest["records"]}
    binding_path = directory / "pair_binding.json"
    if not binding_path.is_file():
        return _refuse(directory, "integrity_error.json", "pair_binding_missing", [
            {"code": "pair_binding_missing", "detail": "pair_binding.json"},
        ])
    binding = load_json(binding_path)["pair_to_record"]
    if scripts is None and (directory / "fixture_scripts.json").is_file():
        scripts = load_json(directory / "fixture_scripts.json")["scripts"]
    scripts = dict(scripts or {})

    identity_errors: list[dict[str, str]] = []
    integrity_errors: list[dict[str, str]] = []
    resolved = []
    seen_pairs: set[int] = set()
    seen_records: set[str] = set()
    for raw in _read_jsonl(directory / "model_inputs.jsonl"):
        if not isinstance(raw, dict):
            identity_errors.append({"code": "illegal_input_row", "detail": type(raw).__name__})
            continue
        pair, pair_errors = resolve_pair_id(raw)
        record_id, record_errors = resolve_record_id(raw)
        row_errors = [*pair_errors, *record_errors]
        if "run_id" in raw or "_harness_run_id" in raw:
            found_run, run_errors = resolve_run_id(raw)
            row_errors.extend(run_errors)
            if not run_errors and found_run != run:
                row_errors.append({"code": "run_id_conflict", "detail": f"{found_run!r} != {run!r}"})
        if row_errors or pair is None or record_id is None:
            identity_errors.extend(row_errors)
            continue
        if pair in seen_pairs or record_id in seen_records:
            identity_errors.append({"code": "duplicate_identity", "detail": f"{pair}:{record_id}"})
            continue
        seen_pairs.add(pair)
        seen_records.add(record_id)
        expected = binding.get(str(pair))
        if expected != record_id:
            integrity_errors.append({
                "code": "pair_binding_mismatch",
                "detail": f"{pair}:{record_id!r} != {expected!r}",
            })
            continue
        stamped = by_record.get(record_id)
        if stamped is None:
            integrity_errors.append({"code": "unbound_record", "detail": record_id})
            continue
        task = raw.get("task")
        if not isinstance(task, dict):
            integrity_errors.append({"code": "missing_task", "detail": record_id})
            continue
        _normalized, digest, task_errors = validate_task(task)
        if task_errors:
            integrity_errors.extend(task_errors)
            continue
        if digest != stamped.get("task_sha256"):
            integrity_errors.append({"code": "task_hash_mismatch", "detail": record_id})
            continue
        resolved.append({
            "_resolved_pair_id": pair,
            "pair_id": pair,
            "record_id": record_id,
            "task": task,
        })
    if identity_errors:
        return _refuse(directory, "identity_error.json", "illegal_identity", identity_errors)
    if integrity_errors:
        return _refuse(directory, "integrity_error.json", "integrity", integrity_errors)

    scheduled = []
    unscheduled = []
    for item in resolved:
        if schedule is not None and item["record_id"] not in schedule:
            unscheduled.append(item["record_id"])
        else:
            scheduled.append(item)
    for item in scheduled:
        if item["record_id"] not in scripts:
            return _refuse(directory, "integrity_error.json", "missing_injected_backend", [
                {"code": "missing_injected_backend", "detail": item["record_id"]},
            ])

    agent = baseline._import_agent()
    groups = shard_groups(scheduled)
    produced_groups = []
    traces = []
    for group in groups:
        produced = []
        for item in group:
            tools = dict(baseline.four_tools() if tool_factory is None else tool_factory(item["record_id"]))
            model = None if model_factory is None else model_factory(item["record_id"])
            try:
                result = baseline.run_profile_case(
                    {"record_id": item["record_id"], "task": item["task"]},
                    scripts[item["record_id"]],
                    tools,
                    model,
                )
            except (agent.ProfileRejected, agent.TaskInputError) as exc:
                return _refuse(directory, "integrity_error.json", "config_or_task", [
                    {"code": type(exc).__name__, "detail": f"{item['record_id']}: {exc}"},
                ])
            if synthetic_only and any(not getattr(tool, "synthetic", False) for tool in result["tools"].values()):
                raise RuntimeError("execution tool is not synthetic")
            traces.append({
                "pair_id": item["pair_id"],
                "record_id": item["record_id"],
                "fail_reason": result["fail_reason"],
                "failure_stage": result["failure_stage"],
                "classified": result["classified"],
                "attempts": result["attempts"],
                "tool_create_attempts": result["tool_create_attempts"],
                "tool_creates": result["tool_creates"],
                "tool_execute_attempts": result["tool_execute_attempts"],
                "tool_executions": result["tool_executions"],
                "elapsed_seconds": result["elapsed_seconds"],
                "released": {name: getattr(tool, "released", None) for name, tool in result["tools"].items()},
            })
            if result["classified"] is False:
                return _refuse(
                    directory,
                    "execution_failure.json",
                    "unclassified_execution",
                    [{"code": "unclassified_execution", "detail": item["record_id"]}],
                    traces,
                )
            prediction = baseline.standalone_prediction(
                pair_id=item["pair_id"],
                record_id=item["record_id"],
                run_id=run,
                raw_final_text=result["raw_final_text"],
                fail_reason=result["fail_reason"],
                observed_task_sha256=result["observed_task_sha256"],
                reconstructed_answer=result["reconstructed_answer"],
                tool_calls=result["tool_execute_attempts"],
                elapsed_seconds=result["elapsed_seconds"],
            )
            produced.append((prediction, baseline._boundary_from_result(item, result), result))
        produced_groups.append(produced)

    shard_dir = directory / "shards"
    shard_dir.mkdir()
    for index, produced in enumerate(produced_groups):
        text = "".join(canonical_json(prediction) + "\n" for prediction, _boundary, _result in produced)
        (shard_dir / f"shard_{index}.jsonl").write_text(text, encoding="utf-8")
    disk_rows = []
    for path in sorted(shard_dir.glob("shard_*.jsonl"), key=lambda item: int(item.stem.rsplit("_", 1)[1])):
        disk_rows.extend(_read_jsonl(path))
    merged = merge_prediction_rows(disk_rows)
    boundaries = [boundary for produced in produced_groups for _prediction, boundary, _result in produced]
    dump_json(directory / "predictions.json", baseline._prediction_document(run, merged))
    dump_json(directory / "run_manifest.json", baseline._run_manifest(view, run, resolved))
    dump_json(directory / "boundary_log.json", {
        "records": boundaries,
        "synthetic": True,
        "model_loaded": False,
    })
    dump_json(directory / "execution_trace.json", {"records": traces, "unscheduled": unscheduled})
    _publication(directory, written=True, reason="predictions_written_not_scored", errors=[])
    return {
        "predictions_written": True,
        "published": True,
        "score_published": False,
        "errors": [],
        "exit": 0,
        "merged_pair_ids": [row["pair_id"] for row in merged],
        "unscheduled": unscheduled,
        "traces": traces,
        "run_id": run,
    }


def _fixture(directory: Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    baseline = _baseline()
    directory.mkdir(parents=True, exist_ok=True)
    bound = baseline._write_dataset(directory, records)
    write_model_inputs(directory, records, bound["manifest"])
    return bound


def _record(pair_id: int, record_id: str, script: Sequence[str], gold: int = 1) -> dict[str, Any]:
    return {
        "pair_id": pair_id,
        "record_id": record_id,
        "parent": "CCO",
        "candidate": "CCO",
        "gold": gold,
        "script": list(script),
    }


def identity_demonstration(directory: Path) -> dict[str, Any]:
    """Show that the old int() coercion no longer reaches the evaluator."""
    from step_03a_identity import legacy_int_coercion

    baseline = _baseline()
    directory = Path(directory)
    cases = []
    for name, value in (("bool_true", True), ("float_1_9", 1.9), ("string_1", "1")):
        case_dir = directory / name
        record = _record(1, "rec-1", [baseline.ANSWER_NO], gold=0)
        bound = _fixture(case_dir, [record])
        task = bound["manifest"]["records"][0]["task"]
        (case_dir / "model_inputs.jsonl").write_text(
            json.dumps({"pair_id": value, "record_id": "rec-1", "task": task}) + "\n",
            encoding="utf-8",
        )
        result = execute_model_inputs(case_dir, run_id="synthetic-identity", dataset=bound)
        cases.append({
            "name": name,
            "before_legacy_int": legacy_int_coercion(value),
            "after_predictions_written": result["predictions_written"],
            "after_score_published": result["score_published"],
            "errors": result["errors"],
            "predictions_file_exists": (case_dir / "predictions.json").exists(),
            "evaluation_report_exists": (case_dir / "evaluation_report.json").exists(),
        })
    conflict_dir = directory / "alias_conflict"
    bound = _fixture(conflict_dir, [_record(0, "rec-0", [baseline.ANSWER_NO], gold=0)])
    task = bound["manifest"]["records"][0]["task"]
    (conflict_dir / "model_inputs.jsonl").write_text(
        json.dumps({"pair_id": 0, "_pair_id": 1, "record_id": "rec-0", "task": task}) + "\n",
        encoding="utf-8",
    )
    conflict = execute_model_inputs(conflict_dir, run_id="synthetic-identity", dataset=bound)
    hidden_dir = directory / "string_hidden_by_int"
    bound = _fixture(hidden_dir, [_record(1, "rec-1", [baseline.ANSWER_NO], gold=0)])
    task = bound["manifest"]["records"][0]["task"]
    (hidden_dir / "model_inputs.jsonl").write_text(
        json.dumps({"pair_id": "1", "_pair_id": 1, "record_id": "rec-1", "task": task}) + "\n",
        encoding="utf-8",
    )
    hidden = execute_model_inputs(hidden_dir, run_id="synthetic-identity", dataset=bound)
    return {
        "before": {
            "adapter": "standalone_prediction previously called int(pair_id) and int(_pair_id)",
            "independent_review": "True, 1.9, and '1' became pair 1 and the strict evaluator published integrity=passed",
        },
        "coerced_values": cases,
        "alias_conflict_predictions_written": conflict["predictions_written"],
        "string_not_hidden_by_int_alias": hidden["errors"],
        "string_alias_predictions_written": hidden["predictions_written"],
    }


def boundary_demonstration(directory: Path) -> dict[str, Any]:
    """Run the CPU failure fixtures through the shared file entry."""
    baseline = _baseline()
    agent = baseline._import_agent()
    directory = Path(directory)
    normal_dir = directory / "normal"
    records = [
        _record(0, "rec-0", [baseline.ANSWER_YES], gold=1),
        _record(1, "rec-1", [baseline.ANSWER_NO], gold=0),
    ]
    bound = _fixture(normal_dir, records)
    normal = execute_model_inputs(
        normal_dir,
        run_id="synthetic-boundary-normal",
        scripts={row["record_id"]: row["script"] for row in records},
        dataset=bound,
    )
    normal_exit = baseline.evaluate_directory(normal_dir)
    shard_rows = []
    for path in sorted((normal_dir / "shards").glob("shard_*.jsonl")):
        shard_rows.append([json.loads(line)["pair_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])

    class CreateFailure(baseline.ScriptedTool):
        async def create(self, instance_id=None, create_kwargs=None, **_kwargs):
            self.created += 1
            raise RuntimeError("create failed")

    create_dir = directory / "create_failure"
    create_records = [_record(0, "rec-0", [baseline.ANSWER_NO])]
    create_bound = _fixture(create_dir, create_records)
    create_tools = baseline.four_tools()
    create_tools["spectral_match"] = CreateFailure("spectral_match")
    create = execute_model_inputs(
        create_dir,
        run_id="synthetic-create",
        scripts={"rec-0": create_records[0]["script"]},
        dataset=create_bound,
        tool_factory=lambda _record_id: create_tools,
    )
    create_prediction = load_json(create_dir / "predictions.json")["predictions"][0]

    class ExecuteFailure(baseline.ScriptedTool):
        async def execute(self, instance_id, arguments):
            raise RuntimeError("execute failed")

    execute_dir = directory / "execute_failure"
    execute_records = [_record(0, "rec-0", [baseline.TOOL_CALL])]
    execute_bound = _fixture(execute_dir, execute_records)
    execute_tools = baseline.four_tools()
    execute_tools["count_atoms"] = ExecuteFailure("count_atoms")
    execute = execute_model_inputs(
        execute_dir,
        run_id="synthetic-execute",
        scripts={"rec-0": execute_records[0]["script"]},
        dataset=execute_bound,
        tool_factory=lambda _record_id: execute_tools,
    )
    execute_prediction = load_json(execute_dir / "predictions.json")["predictions"][0]

    class GenerateFailure(baseline.ScriptedModel):
        def generate(self, **_kwargs):
            raise RuntimeError("generate failed")

    generate_dir = directory / "generate_failure"
    generate_records = [_record(0, "rec-0", [baseline.ANSWER_NO])]
    generate_bound = _fixture(generate_dir, generate_records)
    generate = execute_model_inputs(
        generate_dir,
        run_id="synthetic-generate",
        scripts={"rec-0": generate_records[0]["script"]},
        dataset=generate_bound,
        model_factory=lambda _record_id: GenerateFailure(),
    )
    generate_prediction = load_json(generate_dir / "predictions.json")["predictions"][0]

    class TimeoutModel(baseline.ScriptedModel):
        def generate(self, **_kwargs):
            raise TimeoutError("budget")

    timeout_dir = directory / "timeout"
    timeout_records = [_record(0, "rec-0", [baseline.ANSWER_NO])]
    timeout_bound = _fixture(timeout_dir, timeout_records)
    timeout = execute_model_inputs(
        timeout_dir,
        run_id="synthetic-timeout",
        scripts={"rec-0": timeout_records[0]["script"]},
        dataset=timeout_bound,
        model_factory=lambda _record_id: TimeoutModel(),
    )
    timeout_prediction = load_json(timeout_dir / "predictions.json")["predictions"][0]
    timeout_exit = baseline.evaluate_directory(timeout_dir)
    timeout_report = load_json(timeout_dir / "evaluation_report.json")

    missing_dir = directory / "unscheduled"
    missing_records = [
        _record(0, "rec-0", [baseline.ANSWER_YES], gold=1),
        _record(2, "rec-2", [baseline.ANSWER_NO], gold=0),
    ]
    missing_bound = _fixture(missing_dir, missing_records)
    missing = execute_model_inputs(
        missing_dir,
        run_id="synthetic-unscheduled",
        scripts={row["record_id"]: row["script"] for row in missing_records},
        dataset=missing_bound,
        schedule={"rec-0"},
    )
    missing_predictions = load_json(missing_dir / "predictions.json")["predictions"]
    missing_exit = baseline.evaluate_directory(missing_dir)
    missing_report = load_json(missing_dir / "evaluation_report.json")

    class UnclassifiedTool(baseline.ScriptedTool):
        async def execute(self, instance_id, arguments):
            raise agent.UnclassifiedExecution("cannot classify")

    unclassified_dir = directory / "unclassified"
    unclassified_records = [_record(0, "rec-0", [baseline.TOOL_CALL])]
    unclassified_bound = _fixture(unclassified_dir, unclassified_records)
    unclassified_tools = baseline.four_tools()
    unclassified_tools["count_atoms"] = UnclassifiedTool("count_atoms")
    unclassified = execute_model_inputs(
        unclassified_dir,
        run_id="synthetic-unclassified",
        scripts={"rec-0": unclassified_records[0]["script"]},
        dataset=unclassified_bound,
        tool_factory=lambda _record_id: unclassified_tools,
    )

    integrity_dir = directory / "integrity"
    integrity_records = [_record(0, "rec-0", [baseline.ANSWER_NO])]
    integrity_bound = _fixture(integrity_dir, integrity_records)
    raw_rows = _read_jsonl(integrity_dir / "model_inputs.jsonl")
    raw_rows[0]["task"]["candidate_smiles"] = str(raw_rows[0]["task"]["candidate_smiles"]) + "C"
    (integrity_dir / "model_inputs.jsonl").write_text(
        "\n".join(json.dumps(row) for row in raw_rows) + "\n",
        encoding="utf-8",
    )
    integrity = execute_model_inputs(
        integrity_dir,
        run_id="synthetic-integrity",
        scripts={"rec-0": integrity_records[0]["script"]},
        dataset=integrity_bound,
    )
    return {
        "normal": {
            "merged_pair_ids": normal["merged_pair_ids"],
            "shard_pair_ids": shard_rows,
            "evaluate_exit": normal_exit,
            "pair_id_zero_type": type(normal["merged_pair_ids"][0]).__name__,
        },
        "create_failure": {
            "predictions_written": create["predictions_written"],
            "pair_id": create_prediction["pair_id"],
            "record_id": create_prediction["record_id"],
            "fail_reason": create_prediction["fail_reason"],
            "answer": create_prediction["answer"],
            "released": create["traces"][0]["released"],
            "tool_create_attempts": create["traces"][0]["tool_create_attempts"],
            "tool_creates": create["traces"][0]["tool_creates"],
            "tool_executions": create["traces"][0]["tool_executions"],
        },
        "execute_failure": {
            "pair_id": execute_prediction["pair_id"],
            "fail_reason": execute_prediction["fail_reason"],
            "tool_execute_attempts": execute["traces"][0]["tool_execute_attempts"],
            "tool_executions": execute["traces"][0]["tool_executions"],
            "elapsed_seconds": execute_prediction["cost"]["elapsed_seconds"],
            "tokens_recorded": "tokens" in execute_prediction.get("cost", {}),
        },
        "generate_failure": {
            "pair_id": generate_prediction["pair_id"],
            "fail_reason": generate_prediction["fail_reason"],
            "answer": generate_prediction["answer"],
            "released_count_atoms": generate["traces"][0]["released"]["count_atoms"],
        },
        "timeout": {
            "pair_id": timeout_prediction["pair_id"],
            "fail_reason": timeout_prediction["fail_reason"],
            "answer": timeout_prediction["answer"],
            "evaluate_exit": timeout_exit,
            "pred_label": timeout_report["rows"][0]["pred_label"],
            "invalid_reason": timeout_report["rows"][0]["invalid_reason"],
        },
        "unscheduled": {
            "prediction_record_ids": [row["record_id"] for row in missing_predictions],
            "fail_reasons": [row.get("fail_reason") for row in missing_predictions],
            "evaluate_exit": missing_exit,
            "formal_primary_published": missing_report["formal_primary_published"],
            "errors": [item["code"] for item in missing_report["integrity"]["errors"]],
        },
        "unclassified": {
            "predictions_written": unclassified["predictions_written"],
            "predictions_file_exists": (unclassified_dir / "predictions.json").exists(),
            "trace_record_id": unclassified["errors"][0]["detail"] if unclassified["errors"] else None,
            "attempt_count": len(load_json(unclassified_dir / "execution_failure.json")["traces"][0]["attempts"]),
        },
        "integrity": {
            "predictions_written": integrity["predictions_written"],
            "predictions_file_exists": (integrity_dir / "predictions.json").exists(),
            "evaluation_report_exists": (integrity_dir / "evaluation_report.json").exists(),
            "errors": integrity["errors"],
        },
    }
