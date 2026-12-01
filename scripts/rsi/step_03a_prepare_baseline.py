#!/usr/bin/env python3
"""Prepare the step 03A baseline and stop before any real model run.

CPU only: preflight, audit, assets, dry-run, invalid-battery, readiness, prepare.
Those commands do not load A0 and do not call a predictor.

future-run would use a GPU in a later step. Step 03A refuses to execute it.
future-run also refuses gate-dev, test, and test_2000.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from matching_evaluator import dump_json  # noqa: E402
from step_03a_baseline import (  # noqa: E402
    FROZEN_DIR,
    asset_manifest,
    audit_addendum,
    dry_run,
    future_run,
    handoff_body,
    invalid_battery,
    preflight,
    preservation_report,
    readiness,
    run_plan,
    source_manifest,
    write_static_reports,
)
from step_03a_execute import boundary_demonstration, identity_demonstration  # noqa: E402
from step_03a_predictor import (  # noqa: E402
    audit_frozen_cache,
    cite_locked_weights,
    readiness_flags,
    runtime_dependency_manifest,
)
from step_03a_profile import REPO as PROFILE_REPO  # noqa: E402

SHANGHAI = timezone(timedelta(hours=8))


OLD_03A = PROFILE_REPO / "rsi_runs" / "step_03a_20261130T212759+0800"
PREVIOUS_FIX = PROFILE_REPO / "rsi_runs" / "step_03a_fix_20261201T112715+0800"


def _guard(directory: Path) -> Path:
    resolved = directory.resolve()
    frozen = FROZEN_DIR.resolve()
    protected = [frozen, OLD_03A.resolve(), PREVIOUS_FIX.resolve()]
    for blocked in protected:
        if resolved == blocked or blocked in resolved.parents:
            raise SystemExit("refusing to write inside a frozen or previous 03A directory")
    return directory


def _out(path: str | None) -> Path:
    if not path:
        stamp = datetime.now(SHANGHAI).strftime("%Y%m%dT%H%M%S%z")
        path = str(PROFILE_REPO / "rsi_runs" / f"step_03a_{stamp}")
    return _guard(Path(path))


def _preflight(args: argparse.Namespace) -> int:
    report = preflight(Path(args.frozen) if args.frozen else None)
    if args.out:
        destination = _out(args.out)
        destination.mkdir(parents=True, exist_ok=True)
        dump_json(destination / "data_binding_report.json", report)
    print(f"ok={report['ok']} errors={len(report['errors'])}")
    return 0 if report["ok"] else 2


def _audit(args: argparse.Namespace) -> int:
    report = audit_addendum(Path(args.frozen) if args.frozen else None)
    if args.out:
        destination = _out(args.out)
        destination.mkdir(parents=True, exist_ok=True)
        dump_json(destination / "audit_addendum.json", report)
    rpt1 = report["rpt1"]
    print(
        "source_nonempty="
        f"{rpt1['source_nonempty_intersection']} "
        "union_nonempty="
        f"{rpt1['candidate_union_nonempty_intersection']}"
    )
    return 0


def _assets(args: argparse.Namespace) -> int:
    report = asset_manifest(hash_weights=args.hash_weights, scan_training=args.scan_training)
    if args.out:
        destination = _out(args.out)
        destination.mkdir(parents=True, exist_ok=True)
        dump_json(destination / "a0_asset_manifest.json", report)
    print(f"status={report['status']} selected={report['selection']['selected_load_path']}")
    return 0 if report["selection"]["selected_load_path"] or not args.hash_weights else 2


def _dry_run(args: argparse.Namespace) -> int:
    result = dry_run(_out(args.out), fault=args.fault)
    print(f"exit={result['exit']} run_id={result['run_id']}")
    return result["exit"]


def _invalid(args: argparse.Namespace) -> int:
    result = invalid_battery(_out(args.out))
    print(f"exit={result['exit']}")
    return result["exit"]


def _readiness(args: argparse.Namespace) -> int:
    report = readiness(Path(args.run_dir))
    print(f"ok={report['ok']} errors={','.join(report['errors'])}")
    return 0 if report["ok"] else 2


def _future(args: argparse.Namespace) -> int:
    report = future_run(args.split, execute=args.execute)
    print(f"executed={report['executed']} refused={report['refused']} reason={report.get('reason', 'plan only')}")
    if args.out and report["executed"]:
        raise SystemExit("future-run produced an execution flag")
    return 2 if report["refused"] else 0


def _execute_inputs(args: argparse.Namespace) -> int:
    from step_03a_execute import execute_model_inputs

    directory = _guard(Path(args.out))
    result = execute_model_inputs(directory, run_id=args.run_id)
    print(
        f"predictions_written={result['predictions_written']} "
        f"score_published={result['score_published']}"
    )
    return 0 if result["predictions_written"] else 2


def _fix_prepare(args: argparse.Namespace) -> int:
    if args.out:
        directory = _guard(Path(args.out))
    else:
        stamp = datetime.now(SHANGHAI).strftime("%Y%m%dT%H%M%S%z")
        directory = _guard(PROFILE_REPO / "rsi_runs" / f"step_03a_fix_{stamp}")
    directory.mkdir(parents=True, exist_ok=True)
    before = preservation_report()
    weights = cite_locked_weights()
    binding = preflight()
    coverage = audit_frozen_cache(FROZEN_DIR)
    dependencies = runtime_dependency_manifest()
    fixture = directory / "synthetic_fixture"
    dry = dry_run(fixture)
    ready = readiness(fixture)
    identity = identity_demonstration(directory / "identity")
    boundary = boundary_demonstration(directory / "boundary")
    after = preservation_report()
    cache_complete = all(
        item["row_counts"].get("success") == item["rows"] and item["rows"] > 0
        for item in coverage["splits"].values()
    )
    flags = readiness_flags(
        asset_lock_ok=weights["status"] == "cited_from_independent_review",
        data_integrity_ok=bool(binding["ok"]),
        synthetic_contract_ok=dry["exit"] == 0 and ready["ok"],
        cache_complete=cache_complete,
        strategy_selected=False,
        backend_bound=False,
    )
    example = coverage.get("missing_cache_runtime_example") or {}
    runtime = example.get("runtime") or {}
    identity_ok = all(not case["predictions_file_exists"] and not case["after_score_published"] for case in identity["coerced_values"])
    boundary_ok = (
        boundary["normal"]["merged_pair_ids"] == [0, 1]
        and boundary["create_failure"]["fail_reason"].startswith("tool_create:spectral_match:")
        and boundary["execute_failure"]["tool_execute_attempts"] == 1
        and boundary["execute_failure"]["tool_executions"] == 0
        and boundary["timeout"]["fail_reason"] == "timeout"
        and "rec-2" not in boundary["unscheduled"]["prediction_record_ids"]
        and boundary["unscheduled"]["formal_primary_published"] is False
        and boundary["integrity"]["predictions_file_exists"] is False
        and boundary["unclassified"]["predictions_file_exists"] is False
    )
    network_requests = coverage["network_requests"] + runtime.get("network_requests", 0)
    manifest = {
        "status": "cited_not_rehashed" if weights["status"] == "cited_from_independent_review" else weights["status"],
        "selection": {
            "selected_load_path": weights["selected_load_path"],
            "unresolved": weights["changed"],
        },
        "files": [
            {"name": item["name"], "root": {"sha256": item["sha256"]}}
            for item in weights["files"]
            if item["name"].endswith(".safetensors")
        ],
    }
    dump_json(directory / "predictor_readiness.json", {
        **coverage,
        **flags,
        "similarity_zero_on_miss_is_measured_low_similarity": False,
        "selected_formal_predictor_policy": None,
        "network_requests": network_requests,
    })
    dump_json(directory / "before_after_repro.json", identity)
    dump_json(directory / "execution_boundary_report.json", boundary)
    dump_json(directory / "runtime_dependency_manifest.json", dependencies)
    dump_json(directory / "source_manifest.json", source_manifest())
    dump_json(directory / "worktree_preservation.json", {"before": before, "after": after})
    dump_json(directory / "03B_run_plan.json", run_plan(manifest))
    dump_json(directory / "data_binding_report.json", binding)
    dump_json(directory / "first_turn_render.json", {
        "recomputed_this_round": False,
        "source": "independent acceptance on 2026-12-01",
        "scope": "one synthetic physical input, first-turn prefix only",
        "hf_tokens": 969,
        "text_and_tokens_identical_to_qwen_tool_format": True,
        "not_evidence_for": [
            "full training preprocessing",
            "all multi-turn trajectories",
            "a historical accuracy figure",
        ],
    })
    if args.pytest_log:
        (directory / "pytest.txt").write_text(Path(args.pytest_log).read_text(encoding="utf-8"), encoding="utf-8")
    status = (
        "prepared_pending_independent_review"
        if flags["asset_lock_ok"]
        and flags["data_integrity_ok"]
        and flags["synthetic_contract_ok"]
        and coverage["matches_independent_review_counts"]
        and identity_ok
        and boundary_ok
        and flags["real_inference_ready"] is False
        and network_requests == 0
        and before["mismatch_count"] == 0
        and after["mismatch_count"] == 0
        else "incomplete_with_repair_details"
    )
    dump_json(directory / "handoff.json", handoff_body(
        status=status,
        directory=directory,
        extra={
            "repair": "03A-R1 R2 R3",
            "real_inference_ready": False,
            "real_inference_ready_reasons": flags["real_inference_ready_reasons"],
            "asset_lock_ok": flags["asset_lock_ok"],
            "data_integrity_ok": flags["data_integrity_ok"],
            "synthetic_contract_ok": flags["synthetic_contract_ok"],
            "weight_hashes_recomputed_this_round": False,
            "network_prediction_requests": network_requests,
            "model_loaded": False,
            "predictor_called": False,
            "development_set_scored": False,
            "parent_commits": "filled after the source commit",
            "pending": [
                "GPU assignment",
                "per-item and job time budget",
                "smoke-sample size N",
                "predictor/cache strategy and preparation cost",
                "independent acceptance of this repair",
            ],
        },
    ))
    print(f"status={status} dir={directory} real_inference_ready={flags['real_inference_ready']}")
    return 0 if status == "prepared_pending_independent_review" else 2


def _directed_ok(f1: list[dict], f2: dict, f3: dict) -> bool:
    integrity = {
        "create_task_input": "tool_create",
        "create_profile": "tool_create",
        "execute_task_input": "tool_execute",
        "execute_profile": "tool_execute",
        "generate_profile": "model_generate",
    }
    by_name = {item["name"]: item for item in f1}
    for name, stage in integrity.items():
        case = by_name[name]
        if case["predictions_written"] or case["predictions_file_exists"] or case["score_published"]:
            return False
        if case["failure_stage"] != stage or case["fail_reason"] is not None or case["record_id"] != "rec-0":
            return False
    unknown = by_name["execute_value_error"]
    if unknown["predictions_written"] or unknown["fail_reason"] != "unclassified" or unknown["classified"] is not False:
        return False
    bad = {item["name"] for item in f2["rows"]}
    if bad != {"true_then_zero", "same_value_pair_id", "duplicate_task_field", "duplicate_physical_field"}:
        return False
    if any(item["predictions_written"] or item["score_published"] for item in f2["rows"]):
        return False
    if f2["legal_alias_evaluate_exit"] != 0 or f2["legal_line_evaluate_exit"] != 0:
        return False
    if f2["shard_duplicate_rows"] or f2["shard_legal_pair_ids"] != [0, 2]:
        return False
    statuses = {item["name"]: item for item in f3["cases"]}
    if statuses["legal"]["status"] != "success" or statuses["nan"]["status"] != "invalid_format":
        return False
    if statuses["nan"]["cache_only_ready"] or not statuses["nan"]["refused_before_inference"]:
        return False
    runtime = f3["runtime"]
    return (
        runtime["legal"]["similarity"] == 1.0
        and runtime["empty_object"]["raised"] == "TypeError"
        and runtime["string"]["raised"] == "ValueError"
        and runtime["nan"]["similarity"] == 0.0
        and runtime["nan"]["ok"] is True
        and f3["network_requests"] == 0
    )


def _fix2_prepare(args: argparse.Namespace) -> int:
    if args.out:
        directory = _guard(Path(args.out))
    else:
        stamp = datetime.now(SHANGHAI).strftime("%Y%m%dT%H%M%S%z")
        directory = _guard(PROFILE_REPO / "rsi_runs" / f"step_03a_fix2_{stamp}")
    directory.mkdir(parents=True, exist_ok=True)
    from step_03a_execute import duplicate_json_cases, integrity_and_unknown_cases
    from step_03a_predictor import peak_contract_cases

    before = preservation_report()
    weights = cite_locked_weights()
    binding = preflight()
    coverage = audit_frozen_cache(FROZEN_DIR)
    dependencies = runtime_dependency_manifest()
    fixture = directory / "synthetic_fixture"
    dry = dry_run(fixture)
    ready = readiness(fixture)
    f1 = integrity_and_unknown_cases(directory / "f1")
    f2 = duplicate_json_cases(directory / "f2")
    f3 = peak_contract_cases()
    after = preservation_report()
    cache_complete = all(
        item["row_counts"].get("success") == item["rows"] and item["rows"] > 0
        for item in coverage["splits"].values()
    )
    flags = readiness_flags(
        asset_lock_ok=weights["status"] == "cited_from_independent_review",
        data_integrity_ok=bool(binding["ok"]),
        synthetic_contract_ok=dry["exit"] == 0 and ready["ok"],
        cache_complete=cache_complete,
        strategy_selected=False,
        backend_bound=False,
    )
    example = coverage.get("missing_cache_runtime_example") or {}
    runtime = example.get("runtime") or {}
    network_requests = coverage["network_requests"] + runtime.get("network_requests", 0) + f3["network_requests"]
    directed_ok = _directed_ok(f1, f2, f3)
    search_success = coverage["splits"]["search-dev"]["row_counts"].get("success")
    gate_success = coverage["splits"]["gate-dev"]["row_counts"].get("success")
    dump_json(directory / "predictor_readiness.json", {
        **coverage,
        **flags,
        "peak_contract_cases": f3,
        "valid_hit_rows": {"search-dev": search_success, "gate-dev": gate_success},
        "valid_hits_still_match_review": coverage["matches_independent_review_counts"],
        "similarity_zero_on_miss_is_measured_low_similarity": False,
        "selected_formal_predictor_policy": None,
        "network_requests": network_requests,
        "weight_hashes_recomputed_this_round": False,
    })
    dump_json(directory / "before_after_repro.json", {
        "before": {
            "f1": "TaskInputError, ProfileRejected, and an unknown ValueError were swallowed inside run_agent and published as classified rows.",
            "f2": "json.loads kept the last duplicate key, so a raw pair_id true followed by pair_id 0 became a legal row.",
            "f3": "A non-empty peak list with ok true was classified success without checking that each consumed value is a finite non-bool number.",
        },
        "f1": f1,
        "f2": f2,
        "f3": f3,
    })
    dump_json(directory / "runtime_dependency_manifest.json", dependencies)
    dump_json(directory / "source_manifest.json", source_manifest())
    dump_json(directory / "worktree_preservation.json", {"before": before, "after": after})
    dump_json(directory / "03B_run_plan.json", run_plan({
        "selection": {"selected_load_path": weights["selected_load_path"]},
        "files": [{"name": item["name"], "root": {"sha256": item["sha256"]}} for item in weights["files"]],
    }))
    dump_json(directory / "data_binding_report.json", binding)
    if args.pytest_log:
        (directory / "pytest.txt").write_text(Path(args.pytest_log).read_text(encoding="utf-8"), encoding="utf-8")
    status = (
        "prepared_pending_independent_review"
        if flags["asset_lock_ok"]
        and flags["data_integrity_ok"]
        and flags["synthetic_contract_ok"]
        and flags["real_inference_ready"] is False
        and directed_ok
        and network_requests == 0
        and before["mismatch_count"] == 0
        and after["mismatch_count"] == 0
        else "incomplete_with_repair_details"
    )
    dump_json(directory / "handoff.json", handoff_body(
        status=status,
        directory=directory,
        extra={
            "repair": "03A-F1 F2 F3",
            "real_inference_ready": False,
            "real_inference_ready_reasons": flags["real_inference_ready_reasons"],
            "asset_lock_ok": flags["asset_lock_ok"],
            "data_integrity_ok": flags["data_integrity_ok"],
            "synthetic_contract_ok": flags["synthetic_contract_ok"],
            "directed_f1_f2_f3_ok": directed_ok,
            "valid_hit_rows": {"search-dev": search_success, "gate-dev": gate_success},
            "valid_hits_still_match_review": coverage["matches_independent_review_counts"],
            "weight_hashes_recomputed_this_round": False,
            "full_weight_byte_hashes": "cited from the previous independent review; not recomputed this round",
            "network_prediction_requests": network_requests,
            "model_loaded": False,
            "predictor_called": False,
            "development_set_scored": False,
            "parent_commits": {
                "specmaster": "162cbfebb82f5f13fc06959485fd2f6b42010826",
                "open_agentrl": "36a1fd08bae2253db52c53f3f2ba81769506d19b",
                "llama_factory_readonly": "cabe59a343c89e343dd731798ea21f6fdf9989ca",
            },
            "commits": "filled after the source commit",
            "pending": [
                "GPU assignment",
                "per-item and job time budget",
                "smoke-sample size N",
                "predictor/cache strategy and preparation cost",
                "independent acceptance of this repair",
            ],
        },
    ))
    print(
        f"status={status} dir={directory} real_inference_ready={flags['real_inference_ready']} "
        f"search_success={search_success} gate_success={gate_success}"
    )
    return 0 if status == "prepared_pending_independent_review" else 2


def _prepare(args: argparse.Namespace) -> int:
    directory = _out(args.out)
    directory.mkdir(parents=True, exist_ok=True)
    binding = preflight()
    dump_json(directory / "data_binding_report.json", binding)
    addendum = audit_addendum()
    dump_json(directory / "audit_addendum.json", addendum)
    manifest = asset_manifest(hash_weights=True, scan_training=True)
    dump_json(directory / "a0_asset_manifest.json", manifest)
    fixture = directory / "synthetic_fixture"
    dry = dry_run(fixture)
    battery = invalid_battery(directory / "invalid_battery")
    ready = readiness(fixture)
    dump_json(directory / "readiness.json", ready)
    write_static_reports(directory, manifest=manifest, preflight_report=binding, addendum=addendum)
    if args.pytest_log:
        target = directory / "pytest.txt"
        target.write_text(Path(args.pytest_log).read_text(encoding="utf-8"), encoding="utf-8")
    locked = manifest["selection"]["selected_load_path"] is not None and not manifest["selection"]["unresolved"]
    status = (
        "prepared_pending_independent_review"
        if locked and binding["ok"] and ready["ok"] and dry["exit"] == 0 and battery["exit"] == 0
        else "incomplete_with_asset_details"
    )
    dump_json(directory / "handoff.json", handoff_body(
        status=status,
        directory=directory,
        extra={
            "asset_status": manifest["status"],
            "selected_load_path": manifest["selection"]["selected_load_path"],
            "unresolved": manifest["selection"]["unresolved"],
            "preflight_ok": binding["ok"],
            "synthetic_dry_run_exit": dry["exit"],
            "invalid_battery_exit": battery["exit"],
            "readiness_ok": ready["ok"],
            "commits": "filled after the source commit",
        },
    ))
    print(f"status={status} dir={directory}")
    return 0 if status == "prepared_pending_independent_review" else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="step_03a_prepare_baseline",
        description=(
            "Step 03A CPU harness. preflight, audit, assets, dry-run, invalid-battery, "
            "readiness, and prepare do not load a model and do not call a predictor. "
            "assets --hash-weights reads checkpoint bytes on CPU and still does not load them. "
            "future-run is not executed here; a later 03B execution would use a GPU. "
            "gate-dev, test, and test_2000 are refused."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    preflight_parser = sub.add_parser("preflight", help="CPU. Re-hash the frozen 02B-3 binding. No GPU.")
    preflight_parser.add_argument("--frozen", default=None)
    preflight_parser.add_argument("--out", default=None)
    preflight_parser.set_defaults(func=_preflight)
    audit_parser = sub.add_parser("audit", help="CPU. Write the scaffold and spectrum addendum. No GPU.")
    audit_parser.add_argument("--frozen", default=None)
    audit_parser.add_argument("--out", default=None)
    audit_parser.set_defaults(func=_audit)
    assets_parser = sub.add_parser("assets", help="CPU. Hash or describe A0 files. Does not load weights.")
    assets_parser.add_argument("--out", default=None)
    assets_parser.add_argument("--hash-weights", action="store_true")
    assets_parser.add_argument("--scan-training", action="store_true")
    assets_parser.set_defaults(func=_assets)
    dry_parser = sub.add_parser("dry-run", help="CPU synthetic fixture. No model and no predictor.")
    dry_parser.add_argument("--out", required=True)
    dry_parser.add_argument("--fault", default=None, choices=[
        "duplicate", "missing", "cross-run", "pair-map", "config-hash", "copied-observed",
    ])
    dry_parser.set_defaults(func=_dry_run)
    invalid_parser = sub.add_parser("invalid-battery", help="CPU. Score unrepaired terminal text. No GPU.")
    invalid_parser.add_argument("--out", required=True)
    invalid_parser.set_defaults(func=_invalid)
    ready_parser = sub.add_parser("readiness", help="CPU. Check a fixture directory. No GPU.")
    ready_parser.add_argument("--run-dir", required=True)
    ready_parser.set_defaults(func=_readiness)
    future_parser = sub.add_parser(
        "future-run",
        help="Not executed. A later search-dev run would use a GPU. gate-dev and test are refused.",
    )
    future_parser.add_argument("--split", default="search-dev")
    future_parser.add_argument("--execute", action="store_true")
    future_parser.add_argument("--out", default=None)
    future_parser.set_defaults(func=_future)
    prepare_parser = sub.add_parser(
        "prepare",
        help="CPU. Preflight, audit, hash weights, synthetic dry-run. Does not start 03B or a GPU model.",
    )
    prepare_parser.add_argument("--out", default=None)
    prepare_parser.add_argument("--pytest-log", default=None)
    prepare_parser.set_defaults(func=_prepare)
    execute_parser = sub.add_parser(
        "execute-inputs",
        help="CPU. Read model_inputs.jsonl through the shared entry. Does not load a model.",
    )
    execute_parser.add_argument("--out", required=True)
    execute_parser.add_argument("--run-id", required=True)
    execute_parser.set_defaults(func=_execute_inputs)
    fix_parser = sub.add_parser(
        "fix-prepare",
        help="CPU repair reports. Does not load a model, call a predictor, or score development data.",
    )
    fix_parser.add_argument("--out", default=None)
    fix_parser.add_argument("--pytest-log", default=None)
    fix_parser.set_defaults(func=_fix_prepare)
    fix2_parser = sub.add_parser(
        "fix2-prepare",
        help="CPU. Second 03A repair reports. Does not load a model or score development data.",
    )
    fix2_parser.add_argument("--out", default=None)
    fix2_parser.add_argument("--pytest-log", default=None)
    fix2_parser.set_defaults(func=_fix2_prepare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
