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
    readiness,
    write_static_reports,
)
from step_03a_profile import REPO as PROFILE_REPO  # noqa: E402

SHANGHAI = timezone(timedelta(hours=8))


def _out(path: str | None) -> Path:
    if not path:
        stamp = datetime.now(SHANGHAI).strftime("%Y%m%dT%H%M%S%z")
        path = str(PROFILE_REPO / "rsi_runs" / f"step_03a_{stamp}")
    directory = Path(path)
    frozen = FROZEN_DIR.resolve()
    if directory.resolve() == frozen or frozen in directory.resolve().parents:
        raise SystemExit("refusing to write inside the frozen 02B-3 directory")
    return directory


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
