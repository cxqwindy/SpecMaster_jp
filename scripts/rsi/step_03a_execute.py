"""Shared model_inputs execution entry for the step 03A harness.

The CPU fixture and any later official batch both read this file. This module
does not load A0, call a predictor, or score the frozen development set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from matching_evaluator import DuplicateJsonKey, canonical_json, dump_json, load_json, loads_strict, validate_task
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


def read_jsonl_strict(path: Path) -> tuple[list[Any], list[dict[str, str]]]:
    """Read JSONL and reject duplicate keys before any object is used.

    A repeated key is an integrity error even when both values are equal.
    The parser does not keep the first or last value.
    """
    rows: list[Any] = []
    errors: list[dict[str, str]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(loads_strict(line))
        except DuplicateJsonKey as exc:
            errors.append({
                "code": "duplicate_json_key",
                "detail": f"{Path(path).name}:{line_number}:{exc.key}",
            })
        except json.JSONDecodeError as exc:
            errors.append({
                "code": "parse_error",
                "detail": f"{Path(path).name}:{line_number}:{exc.msg}",
            })
    if errors:
        return [], errors
    return rows, []


def merge_shard_directory(shard_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Re-read shard files with the strict loader, then merge by global pair id."""
    errors: list[dict[str, str]] = []
    rows: list[Any] = []
    paths = sorted(Path(shard_dir).glob("shard_*.jsonl"), key=lambda item: int(item.stem.rsplit("_", 1)[1]))
    for path in paths:
        loaded, row_errors = read_jsonl_strict(path)
        errors.extend(row_errors)
        if not row_errors:
            rows.extend(loaded)
    if errors:
        return [], errors
    try:
        return merge_prediction_rows(rows), []
    except InputIdentityError as exc:
        return [], exc.errors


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
    try:
        binding = load_json(binding_path)["pair_to_record"]
    except DuplicateJsonKey as exc:
        return _refuse(directory, "integrity_error.json", "duplicate_json_key", [
            {"code": "duplicate_json_key", "detail": f"pair_binding.json:{exc.key}"},
        ])
    script_path = directory / "fixture_scripts.json"
    if scripts is None and script_path.is_file():
        try:
            scripts = load_json(script_path)["scripts"]
        except DuplicateJsonKey as exc:
            return _refuse(directory, "integrity_error.json", "duplicate_json_key", [
                {"code": "duplicate_json_key", "detail": f"fixture_scripts.json:{exc.key}"},
            ])
    scripts = dict(scripts or {})
    raw_rows, input_errors = read_jsonl_strict(directory / "model_inputs.jsonl")
    if input_errors:
        return _refuse(directory, "integrity_error.json", "duplicate_or_invalid_json", input_errors)

    identity_errors: list[dict[str, str]] = []
    integrity_errors: list[dict[str, str]] = []
    resolved = []
    seen_pairs: set[int] = set()
    seen_records: set[str] = set()
    for raw in raw_rows:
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
            except agent.ExecutionIntegrityError as exc:
                context = exc.context
                traces.append({
                    "pair_id": item["pair_id"],
                    "record_id": item["record_id"],
                    "fail_reason": None,
                    "failure_stage": context.get("stage"),
                    "classified": False,
                    "integrity": True,
                    "exception_type": context.get("exception_type"),
                    "attempts": context.get("attempts"),
                    "raw_final_text": context.get("raw_final_text"),
                    "elapsed_seconds": context.get("elapsed_seconds"),
                    "released": {name: getattr(tool, "released", None) for name, tool in tools.items()},
                    "score_published": False,
                })
                return _refuse(directory, "integrity_error.json", "integrity_exception", [
                    {
                        "code": str(context.get("exception_type")),
                        "detail": f"{item['record_id']}:{context.get('stage')}:{exc.original}",
                    },
                ], traces)
            except (agent.ProfileRejected, agent.TaskInputError) as exc:
                return _refuse(directory, "integrity_error.json", "config_or_task", [
                    {"code": type(exc).__name__, "detail": f"{item['record_id']}: {exc}"},
                ], traces)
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
    merged, shard_errors = merge_shard_directory(shard_dir)
    if shard_errors:
        return _refuse(directory, "integrity_error.json", "shard_json", shard_errors, traces)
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
        loaded, shard_errors = read_jsonl_strict(path)
        if shard_errors:
            raise RuntimeError(json.dumps(shard_errors))
        shard_rows.append([row["pair_id"] for row in loaded])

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
    raw_rows, read_errors = read_jsonl_strict(integrity_dir / "model_inputs.jsonl")
    if read_errors:
        raise RuntimeError(json.dumps(read_errors))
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


def _three_records(directory: Path) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    baseline = _baseline()
    records = [
        _record(0, "rec-0", [baseline.TOOL_CALL, baseline.ANSWER_YES], gold=1),
        _record(1, "rec-1", [baseline.ANSWER_YES], gold=1),
        _record(2, "rec-2", [baseline.ANSWER_NO], gold=0),
    ]
    return baseline, records, _fixture(directory, records)


def _run_injection(directory: Path, *, tool_factory=None, model_factory=None) -> dict[str, Any]:
    _baseline_module, records, bound = _three_records(directory)
    before = (directory / "model_inputs.jsonl").read_bytes()
    result = execute_model_inputs(
        directory,
        run_id="synthetic-fix2",
        scripts={row["record_id"]: row["script"] for row in records},
        dataset=bound,
        tool_factory=tool_factory,
        model_factory=model_factory,
    )
    error_path = directory / "integrity_error.json"
    failure_path = directory / "execution_failure.json"
    saved = load_json(error_path if error_path.is_file() else failure_path)
    publication = load_json(directory / "publication.json")
    traces = saved.get("traces") or []
    failing = traces[-1] if traces else {}
    return {
        "predictions_written": result["predictions_written"],
        "predictions_file_exists": (directory / "predictions.json").exists(),
        "evaluation_report_exists": (directory / "evaluation_report.json").exists(),
        "score_published": publication["score_published"],
        "errors": result["errors"],
        "pair_id": failing.get("pair_id"),
        "record_id": failing.get("record_id"),
        "failure_stage": failing.get("failure_stage"),
        "exception_type": failing.get("exception_type"),
        "fail_reason": failing.get("fail_reason"),
        "classified": failing.get("classified"),
        "attempts": failing.get("attempts"),
        "raw_final_text": failing.get("raw_final_text"),
        "elapsed_seconds": failing.get("elapsed_seconds"),
        "released": failing.get("released"),
        "trace_record_ids": [item.get("record_id") for item in traces],
        "input_unchanged": (directory / "model_inputs.jsonl").read_bytes() == before,
    }


def integrity_and_unknown_cases(directory: Path) -> list[dict[str, Any]]:
    """Inject integrity and unknown exceptions through the file entry."""
    baseline = _baseline()
    agent = baseline._import_agent()
    directory = Path(directory)
    cases = []

    class CreateFault(baseline.ScriptedTool):
        def __init__(self, name: str, error: BaseException):
            super().__init__(name)
            self.error = error

        async def create(self, instance_id=None, create_kwargs=None, **_kwargs):
            self.created += 1
            raise self.error

    class ExecuteFault(baseline.ScriptedTool):
        def __init__(self, name: str, error: BaseException):
            super().__init__(name)
            self.error = error

        async def execute(self, instance_id, arguments):
            raise self.error

    class GenerateFault(baseline.ScriptedModel):
        def generate(self, **_kwargs):
            raise agent.ProfileRejected(["count_atoms"])

    specifications = [
        ("create_task_input", "tool_create", CreateFault("spectral_match", agent.TaskInputError("bad task")), None),
        ("create_profile", "tool_create", CreateFault("spectral_match", agent.ProfileRejected(["spectral_match"])), None),
        ("execute_task_input", "tool_execute", ExecuteFault("count_atoms", agent.TaskInputError("bad task")), None),
        ("execute_profile", "tool_execute", ExecuteFault("count_atoms", agent.ProfileRejected(["count_atoms"])), None),
        ("generate_profile", "model_generate", None, GenerateFault),
        ("execute_value_error", "tool_execute", ExecuteFault("count_atoms", ValueError("unknown")), None),
    ]
    for name, stage, tool, model_type in specifications:
        case_dir = directory / name
        held: dict[str, Any] = {}

        def factory(record_id: str, tool=tool, held=held) -> dict[str, Any]:
            tools = baseline.four_tools()
            if record_id == "rec-0" and tool is not None:
                tools[tool.name] = tool
                held["tools"] = tools
            return tools

        def models(record_id: str, model_type=model_type):
            if record_id == "rec-0" and model_type is not None:
                return model_type()
            return None

        report = _run_injection(
            case_dir,
            tool_factory=factory,
            model_factory=models if model_type is not None else None,
        )
        report["name"] = name
        report["injected_stage"] = stage
        cases.append(report)
    return cases


def duplicate_json_cases(directory: Path) -> dict[str, Any]:
    """Feed raw JSON text with repeated keys through the file entry and shard merge."""
    baseline = _baseline()
    directory = Path(directory)
    results = []

    def task_text(bound: Mapping[str, Any]) -> str:
        return json.dumps(bound["manifest"]["records"][0]["task"], ensure_ascii=False)

    def one_row(name: str, line: str) -> dict[str, Any]:
        case_dir = directory / name
        record = _record(0, "rec-0", [baseline.ANSWER_YES], gold=1)
        bound = _fixture(case_dir, [record])
        path = case_dir / "model_inputs.jsonl"
        path.write_text(line.replace("__TASK__", task_text(bound)) + "\n", encoding="utf-8")
        before = path.read_bytes()
        result = execute_model_inputs(
            case_dir,
            run_id="synthetic-json",
            scripts={"rec-0": record["script"]},
            dataset=bound,
        )
        return {
            "name": name,
            "predictions_written": result["predictions_written"],
            "predictions_file_exists": (case_dir / "predictions.json").exists(),
            "evaluation_report_exists": (case_dir / "evaluation_report.json").exists(),
            "score_published": False if not (case_dir / "publication.json").is_file() else load_json(case_dir / "publication.json")["score_published"],
            "errors": result["errors"],
            "input_unchanged": path.read_bytes() == before,
        }

    results.append(one_row(
        "true_then_zero",
        '{"pair_id":true,"pair_id":0,"record_id":"rec-0","task":__TASK__}',
    ))
    results.append(one_row(
        "same_value_pair_id",
        '{"pair_id":0,"pair_id":0,"record_id":"rec-0","task":__TASK__}',
    ))
    record = _record(0, "rec-0", [baseline.ANSWER_YES], gold=1)
    field_dir = directory / "duplicate_task_field"
    field_bound = _fixture(field_dir, [record])
    field_task = json.dumps(field_bound["manifest"]["records"][0]["task"], ensure_ascii=False)
    field_line = '{"pair_id":0,"record_id":"rec-0","task":{"candidate_smiles":"CCO",' + field_task[1:] + '}\n'
    field_path = field_dir / "model_inputs.jsonl"
    field_path.write_text(field_line, encoding="utf-8")
    field_before = field_path.read_bytes()
    field = execute_model_inputs(field_dir, run_id="synthetic-json", scripts={"rec-0": record["script"]}, dataset=field_bound)
    results.append({
        "name": "duplicate_task_field",
        "predictions_written": field["predictions_written"],
        "predictions_file_exists": (field_dir / "predictions.json").exists(),
        "evaluation_report_exists": (field_dir / "evaluation_report.json").exists(),
        "score_published": load_json(field_dir / "publication.json")["score_published"],
        "errors": field["errors"],
        "input_unchanged": field_path.read_bytes() == field_before,
    })
    task_dir = directory / "duplicate_physical_field"
    bound = _fixture(task_dir, [record])
    task = bound["manifest"]["records"][0]["task"]
    rendered = json.dumps(task, ensure_ascii=False)
    needle = '"delta (ppm)": 57.8'
    if needle not in rendered:
        needle = '"delta (ppm)":57.8'
    rendered = rendered.replace(needle, needle + ", " + needle, 1)
    line = '{"pair_id":0,"record_id":"rec-0","task":' + rendered + '}\n'
    target = task_dir / "model_inputs.jsonl"
    target.write_text(line, encoding="utf-8")
    before = target.read_bytes()
    physical = execute_model_inputs(task_dir, run_id="synthetic-json", scripts={"rec-0": record["script"]}, dataset=bound)
    results.append({
        "name": "duplicate_physical_field",
        "predictions_written": physical["predictions_written"],
        "predictions_file_exists": (task_dir / "predictions.json").exists(),
        "evaluation_report_exists": (task_dir / "evaluation_report.json").exists(),
        "score_published": load_json(task_dir / "publication.json")["score_published"],
        "errors": physical["errors"],
        "input_unchanged": target.read_bytes() == before,
    })
    alias_dir = directory / "legal_alias"
    alias_record = _record(0, "rec-0", [baseline.ANSWER_YES], gold=1)
    alias_bound = _fixture(alias_dir, [alias_record])
    alias_task = json.dumps(alias_bound["manifest"]["records"][0]["task"], ensure_ascii=False)
    (alias_dir / "model_inputs.jsonl").write_text(
        '{"pair_id":0,"_pair_id":0,"record_id":"rec-0","task":' + alias_task + '}\n',
        encoding="utf-8",
    )
    alias = execute_model_inputs(
        alias_dir,
        run_id="synthetic-alias",
        scripts={"rec-0": alias_record["script"]},
        dataset=alias_bound,
    )
    alias_exit = baseline.evaluate_directory(alias_dir) if alias["predictions_written"] else None
    conflict_dir = directory / "conflict_alias"
    conflict_record = _record(0, "rec-0", [baseline.ANSWER_YES], gold=1)
    conflict_bound = _fixture(conflict_dir, [conflict_record])
    conflict_task = json.dumps(conflict_bound["manifest"]["records"][0]["task"], ensure_ascii=False)
    conflict_path = conflict_dir / "model_inputs.jsonl"
    conflict_path.write_text(
        '{"pair_id":0,"_pair_id":1,"record_id":"rec-0","task":' + conflict_task + '}\n',
        encoding="utf-8",
    )
    conflict_before = conflict_path.read_bytes()
    conflict = execute_model_inputs(
        conflict_dir,
        run_id="synthetic-json",
        scripts={"rec-0": conflict_record["script"]},
        dataset=conflict_bound,
    )
    legal_dir = directory / "legal_line"
    legal_record = _record(0, "rec-0", [baseline.ANSWER_YES], gold=1)
    legal_bound = _fixture(legal_dir, [legal_record])
    legal = execute_model_inputs(
        legal_dir,
        run_id="synthetic-legal",
        scripts={"rec-0": legal_record["script"]},
        dataset=legal_bound,
    )
    legal_exit = baseline.evaluate_directory(legal_dir) if legal["predictions_written"] else None
    shard_dir = directory / "shard_duplicate"
    shard_dir.mkdir(parents=True, exist_ok=True)
    (shard_dir / "shard_0.jsonl").write_text(
        '{"pair_id":true,"pair_id":0,"record_id":"rec-0","_pair_id":0,"run_id":"synthetic-json","_harness_run_id":"synthetic-json","answer":"Yes."}\n',
        encoding="utf-8",
    )
    (shard_dir / "shard_1.jsonl").write_text(
        '{"pair_id":1,"_pair_id":1,"record_id":"rec-1","run_id":"synthetic-json","_harness_run_id":"synthetic-json","answer":"No."}\n',
        encoding="utf-8",
    )
    merged, shard_errors = merge_shard_directory(shard_dir)
    legal_shard = directory / "shard_legal"
    legal_shard.mkdir(parents=True)
    (legal_shard / "shard_0.jsonl").write_text(
        "\n".join([
            '{"pair_id":2,"_pair_id":2,"record_id":"rec-2","run_id":"synthetic-json","_harness_run_id":"synthetic-json","answer":"No."}',
            '{"pair_id":0,"_pair_id":0,"record_id":"rec-0","run_id":"synthetic-json","_harness_run_id":"synthetic-json","answer":"Yes."}',
        ]) + "\n",
        encoding="utf-8",
    )
    legal_merged, legal_errors = merge_shard_directory(legal_shard)
    return {
        "rows": results,
        "legal_alias_predictions_written": alias["predictions_written"],
        "legal_alias_pair_id": None if not alias["predictions_written"] else load_json(alias_dir / "predictions.json")["predictions"][0]["pair_id"],
        "legal_alias_evaluate_exit": alias_exit,
        "conflict_alias_predictions_written": conflict["predictions_written"],
        "conflict_alias_errors": conflict["errors"],
        "conflict_alias_input_unchanged": conflict_path.read_bytes() == conflict_before,
        "legal_line_predictions_written": legal["predictions_written"],
        "legal_line_pair_id": None if not legal["predictions_written"] else load_json(legal_dir / "predictions.json")["predictions"][0]["pair_id"],
        "legal_line_evaluate_exit": legal_exit,
        "shard_duplicate_rows": merged,
        "shard_duplicate_errors": shard_errors,
        "shard_legal_pair_ids": [row["pair_id"] for row in legal_merged],
        "shard_legal_errors": legal_errors,
    }
