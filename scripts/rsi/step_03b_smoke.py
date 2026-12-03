#!/usr/bin/env python3
"""Step 03B real smoke: derive 16 search-dev rows, freeze their predictions, then run A0.

prepare is CPU-only. run is the single authorized execution. summarize only reads
the run directory. This module does not import torch unless the worker command
is launched with one visible GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from matching_evaluator import (  # noqa: E402
    CONFIG_SCHEMA,
    DATASET_SCHEMA,
    EVALUATED_VERSION_RE,
    EVALUATOR_VERSION,
    GOLD_SCHEMA,
    PREDICTION_SCHEMA,
    RUN_SCHEMA,
    canonical_json,
    check_gold_sidecar,
    dump_json,
    load_config,
    load_json,
    loads_strict,
    prepare_dataset,
    sha256_text,
    validate_task,
)
from step_03a_baseline import (  # noqa: E402
    evaluate_directory,
    physical_task,
    preservation_report,
    standalone_prediction,
)
from step_03a_execute import merge_prediction_rows, read_jsonl_strict  # noqa: E402
from step_03a_identity import require_pair_id, require_record_id  # noqa: E402
from step_03a_predictor import (  # noqa: E402
    RECORDED_WEIGHTS,
    RUNTIME_FILES,
    classify_prediction,
    file_sha256,
    finite_shift,
    first_wins_index,
    lookup_cached_prediction,
)
from step_03a_profile import (  # noqa: E402
    A0_PROFILE,
    A0_ROOT,
    FROZEN_DIR,
    LOGICAL_DATA_SHA256,
    OA_ROOT,
    PREDICTION_CACHE,
    TOOL_NAMES,
)

SHANGHAI = timezone(timedelta(hours=8))
DOMAIN = "step_03b.smoke.v1"
CLIENT_PATH = REPO / "perturbation_generator" / "nmr_predictor.py"
EXPECTED_CLIENT_SHA = "7275459b2f92256040476f0e0adf6118d5357027018a6d702083300c20117e77"
LEGACY_CACHE_SHA = "6cf48dd240a81b6f8653cdc8fb49eac40d9fe17ab4013b1bda709a9deaf3898b"
TRANSIENT_HTTP = {429, 502, 503, 504}
TRANSIENT_ERRORS = {"TimeoutError", "URLError", "HTTPError", "ConnectionError", "ConnectionResetError", "RemoteDisconnected"}
FORBIDDEN_JOB_KEYS = {
    "gold_label",
    "parent_gt_smiles",
    "_label",
    "gt",
    "split",
    "selection_rank",
    "path",
    "source_group_id",
    "user_json",
}
REGISTERED_PATHS = (
    "scripts/rsi/step_03b_smoke.py",
    "tests/test_step_03b_smoke.py",
    "docs/rsi/step_03b/run_config.json",
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return datetime.now(SHANGHAI).strftime("%Y%m%dT%H%M%S%z")


def _sha_bytes(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _plain_json(value: Any) -> Any:
    if value is None:
        return {}
    raw = value.to_dict() if hasattr(value, "to_dict") else value
    try:
        return json.loads(json.dumps(raw, default=str, allow_nan=False))
    except (TypeError, ValueError):
        return {"unserializable": type(raw).__name__}


def _dump_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n"
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class RunClock:
    """Monotonic budget. Retries do not move the start."""

    def __init__(self, seconds: float, start: float | None = None):
        self.seconds = float(seconds)
        self.start = time.monotonic() if start is None else float(start)

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def remaining(self) -> float:
        return self.seconds - self.elapsed()

    def expired(self) -> bool:
        return self.remaining() <= 0


def load_approved_config(path: Path) -> dict[str, Any]:
    config = load_json(Path(path))
    if config.get("schema_version") != "step03b.approved-run-config.v1":
        raise SystemExit("approved config schema is not step03b.approved-run-config.v1")
    if config.get("authorization", {}).get("real_execution_authorized") is not True:
        raise SystemExit("approved config does not authorize a real run")
    return config


def selection_digest(record_id: str, domain: str = DOMAIN) -> str:
    return _sha_bytes(domain + "\0" + record_id)


def ordered_id_sha256(record_ids: Sequence[str]) -> str:
    return _sha_bytes("".join(record_id + "\n" for record_id in record_ids))


def select_rows(rows: Sequence[Mapping[str, Any]], *, domain: str, n: int) -> list[dict[str, Any]]:
    """Hash only record_id. Labels, cache state, and pair ids do not affect order."""
    ranked = []
    seen: set[str] = set()
    for row in rows:
        record_id = row.get("record_id")
        if not isinstance(record_id, str) or record_id in seen:
            continue
        seen.add(record_id)
        ranked.append((selection_digest(record_id, domain), record_id, row))
    ranked.sort(key=lambda item: (item[0], item[1]))
    selected = []
    for rank, (digest, record_id, row) in enumerate(ranked[:n]):
        selected.append({
            "selection_rank": rank,
            "selection_sha256": digest,
            "pair_id": row.get("pair_id"),
            "record_id": record_id,
            "worker_slot": rank % 8,
            "task": row.get("task"),
        })
    return selected


def verify_selection(selected: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> list[dict[str, str]]:
    errors = []
    expected = config["selection"]["expected_records"]
    got_ids = [row["record_id"] for row in selected]
    if ordered_id_sha256(got_ids) != config["selection"]["ordered_record_ids_sha256"]:
        errors.append({"code": "selection_hash", "detail": ordered_id_sha256(got_ids)})
    if len(selected) != len(expected):
        errors.append({"code": "selection_count", "detail": str(len(selected))})
    for got, want in zip(selected, expected):
        if got["record_id"] != want["record_id"] or got["pair_id"] != want["pair_id"]:
            errors.append({
                "code": "selection_identity",
                "detail": f"{got['record_id']}:{got['pair_id']} != {want['record_id']}:{want['pair_id']}",
            })
            break
        if got["selection_sha256"] != want["selection_sha256"] or got["worker_slot"] != want["worker_slot"]:
            errors.append({"code": "selection_rank", "detail": got["record_id"]})
            break
    return errors


def job_envelope(row: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """Physical task plus the outer identity. Gold and sampling rank stay out."""
    task = physical_task(row)
    envelope = {
        "pair_id": row["pair_id"],
        "record_id": row["record_id"],
        "run_id": run_id,
        "task": task,
    }
    leaked = [key for key in envelope if key in FORBIDDEN_JOB_KEYS]
    leaked.extend(key for key in task if key in FORBIDDEN_JOB_KEYS)
    if leaked:
        raise RuntimeError("worker envelope contains " + ",".join(leaked))
    return envelope


def execution_binding(mode: str, *, scripts: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Separate a synthetic CPU backend from the real model backend."""
    if mode not in {"synthetic", "real"}:
        return {"accepted": False, "reason": "unknown_backend"}
    if mode == "real" and scripts:
        return {
            "accepted": False,
            "backend": "real",
            "reason": "real_backend_refuses_fixture_scripts",
            "model_loaded": False,
            "synthetic": False,
        }
    if mode == "synthetic":
        return {
            "accepted": True,
            "backend": "synthetic",
            "model_loaded": False,
            "predictor_called": False,
            "synthetic": True,
            "allow_remote_predict": False,
        }
    return {
        "accepted": True,
        "backend": "real",
        "model_loaded": False,
        "model_loaded_requires_worker_evidence": True,
        "synthetic": False,
        "allow_remote_predict": False,
        "profile": A0_PROFILE,
        "tool_names": list(TOOL_NAMES),
    }


def model_loaded_from_evidence(ready_files: Sequence[Mapping[str, Any]]) -> bool:
    """A boolean flag alone is not evidence that A0 was loaded."""
    if len(ready_files) != 8:
        return False
    for item in ready_files:
        if item.get("model_loaded") is not True:
            return False
        if not item.get("weights_path") or not item.get("device_uuid") or not item.get("generation_parameters"):
            return False
        if item.get("backend") != "real":
            return False
    return True


def prediction_is_usable(prediction: Any, task: Mapping[str, Any]) -> str:
    return classify_prediction(prediction, task)


def retry_allowed(
    *,
    attempts_already_used: int,
    http_status: int | None,
    error_name: str | None,
    identity_conflict: bool,
    parsed: bool,
    peak_status: str | None,
) -> bool:
    """One retry, and only for a transient network or service failure."""
    if attempts_already_used >= 1 or identity_conflict:
        return False
    if error_name in TRANSIENT_ERRORS or http_status in TRANSIENT_HTTP:
        return True
    if parsed and peak_status != "success":
        return False
    return False


def response_identity(payload: Any, query_smiles: str, canonical: Callable[[str], str | None]) -> tuple[Any, str | None]:
    """Return the object bound to this candidate. Lists are never taken by position."""
    query_key = canonical(query_smiles)

    def _match(item: Mapping[str, Any]) -> str | None:
        for key in ("smiles", "smiles_with_atom_order", "canonical_smiles", "input_smiles"):
            value = item.get(key)
            if isinstance(value, str) and value:
                return canonical(value)
        return None

    if isinstance(payload, list):
        identified = []
        for item in payload:
            if not isinstance(item, dict):
                return None, "batch_item_not_object"
            found = _match(item)
            if found is None:
                return None, "batch_without_molecule_id"
            identified.append((found, item))
        hits = [item for found, item in identified if query_key is not None and found == query_key]
        if len(hits) != 1:
            return None, "batch_identity_conflict"
        return hits[0], None
    if not isinstance(payload, dict):
        return None, "payload_not_object"
    nested = payload.get("results")
    if isinstance(nested, list):
        return response_identity(nested, query_smiles, canonical)
    found = _match(payload)
    if found is not None and query_key is not None and found != query_key:
        return None, "identity_conflict"
    return payload, None


def _predictor():
    path = str(REPO / "perturbation_generator")
    if path not in sys.path:
        sys.path.insert(0, path)
    import nmr_predictor

    return nmr_predictor


def _store_prediction(cache: dict[str, dict[str, Any]], smiles: str, task: Mapping[str, Any], prediction: Mapping[str, Any]) -> None:
    stored = {
        "ok": True,
        "c_peaks": list(prediction.get("c_peaks") or []),
        "h_peaks": list(prediction.get("h_peaks") or []),
    }
    cache[smiles] = stored
    if str(OA_ROOT) not in sys.path:
        sys.path.insert(0, str(OA_ROOT))
    from recipe.nmr_matching_agent.task_input import normalize_task_input

    aliases = [normalize_task_input(task)["candidate_smiles"]]
    canonical = _predictor()._canonical(smiles)
    if canonical:
        aliases.append(canonical)
    for alias in aliases:
        if alias and alias != smiles:
            cache[alias] = stored


def _rejected_peaks() -> dict[str, Any]:
    """A container classify_prediction rejects. Do not coerce it into an empty list."""
    return {"ok": True, "c_peaks": {"rejected": True}, "h_peaks": {"rejected": True}}


def _atom_payload_rejected(payload: Mapping[str, Any]) -> bool:
    """Reject illegal atom containers before the extractor calls float()."""
    shifts = payload.get("atoms_shift")
    if not isinstance(shifts, list) or not shifts:
        return True
    for value in shifts:
        if value is None:
            continue
        if not finite_shift(value):
            return True
    for key in ("C_groups", "H_groups"):
        if payload.get(key) is None:
            continue
        groups = payload.get(key)
        if not isinstance(groups, list):
            return True
        for group in groups:
            if not isinstance(group, list):
                return True
            for index in group:
                if isinstance(index, bool) or not isinstance(index, int):
                    return True
                if index <= 0 or index > len(shifts):
                    return True
    smiles = payload.get("smiles_with_atom_order")
    if smiles is not None and not isinstance(smiles, str):
        return True
    return False


def peaks_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return _rejected_peaks()
    _extract_peaks_from_result = _predictor()._extract_peaks_from_result

    if payload.get("atoms_shift") or payload.get("C_groups") is not None or payload.get("smiles_with_atom_order"):
        if _atom_payload_rejected(payload):
            return _rejected_peaks()
        extracted = _extract_peaks_from_result(dict(payload))
        c_peaks = extracted.get("c_peaks")
        h_peaks = extracted.get("h_peaks")
        if not isinstance(c_peaks, list) or not isinstance(h_peaks, list):
            return _rejected_peaks()
        if any(not finite_shift(item) for item in [*c_peaks, *h_peaks]):
            return _rejected_peaks()
        return {"ok": extracted.get("ok") is True, "c_peaks": c_peaks, "h_peaks": h_peaks}
    if "c_peaks" in payload or "h_peaks" in payload or "ok" in payload:
        return {
            "ok": payload.get("ok"),
            "c_peaks": payload["c_peaks"] if "c_peaks" in payload else None,
            "h_peaks": payload["h_peaks"] if "h_peaks" in payload else None,
        }
    return {"ok": False, "c_peaks": None, "h_peaks": None}


def public_endpoint(url: str) -> dict[str, Any]:
    parsed = urlparse(url)
    return {
        "scheme": parsed.scheme,
        "hostname": parsed.hostname,
        "port": parsed.port,
        "legacy": os.environ.get("NMR_PREDICT_URL_LEGACY", "0") == "1",
    }


def describe_predictor() -> dict[str, Any]:
    """Read the existing client settings. This does not send a request or print a token."""
    url = os.environ.get("NMR_PREDICT_URL", "http://192.168.201.63:7813")
    client_sha = file_sha256(CLIENT_PATH)
    return {
        "endpoint": public_endpoint(url),
        "client_path": str(CLIENT_PATH),
        "client_sha256": client_sha,
        "client_sha_matches_approved": client_sha == EXPECTED_CLIENT_SHA,
        "token_present": bool(os.environ.get("NMR_PREDICT_TOKEN")),
        "configured_timeout_seconds": os.environ.get("NMR_PREDICT_TIMEOUT_S"),
        "preserved_request_defaults": {
            "solvent": "CDCl3",
            "mhz_h": 400.0,
            "plot": False,
            "return_image": "none",
        },
        "automatic_backend_fallback": False,
        "backend_version": "unknown",
    }


def _redact(value: Any) -> Any:
    secret = ("token", "authorization", "api_key", "apikey", "password", "secret")
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if any(part in str(key).lower() for part in secret):
                redacted[key] = "[redacted]"
            else:
                redacted[key] = _redact(item)
        return redacted
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def http_transport(smiles: str, timeout_s: float) -> dict[str, Any]:
    """One POST /predict using the existing request body. No backend switch on failure."""
    import urllib.error
    import urllib.request

    url = os.environ.get("NMR_PREDICT_URL", "http://192.168.201.63:7813").rstrip("/")
    body = json.dumps({
        "smiles": smiles,
        "solvent": "CDCl3",
        "mhz_h": 400.0,
        "plot": False,
        "return_image": "none",
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("NMR_PREDICT_TOKEN", "")
    if token:
        headers["X-API-Token"] = token
    request = urllib.request.Request(url + "/predict", data=body, headers=headers, method="POST")
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            raw = response.read()
            status = int(response.status)
            error_name = None
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        status = int(exc.code)
        error_name = "HTTPError"
    except Exception as exc:
        raw = b""
        status = None
        error_name = type(exc).__name__
    payload = None
    parsed = False
    if raw:
        try:
            payload = json.loads(raw.decode("utf-8"))
            parsed = True
        except (UnicodeError, json.JSONDecodeError):
            parsed = False
    return {
        "http_status": status,
        "error_name": error_name,
        "parsed": parsed,
        "payload": payload,
        "raw": raw,
        "started_at": started,
        "ended_at": time.time(),
    }


def _bounded_command(
    command: Sequence[str],
    timeout_s: float,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
) -> dict[str, Any]:
    """Run one process group and kill it when the budget ends. Do not wait out the child."""
    started = time.monotonic()
    process = subprocess.Popen(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        env=None if env is None else dict(env),
        cwd=cwd,
    )
    killed = False
    try:
        stdout, stderr = process.communicate(timeout=max(0.0, timeout_s))
    except subprocess.TimeoutExpired:
        killed = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = b"", b""
    return {
        "returncode": process.poll(),
        "stdout": stdout or b"",
        "stderr": stderr or b"",
        "killed": killed,
        "elapsed_seconds": time.monotonic() - started,
        "pid": process.pid,
    }


def legacy_transport(smiles: str, timeout_s: float) -> dict[str, Any]:
    """Explicit legacy deployment only. Pair by canonical identity, and kill the call at timeout_s."""
    started = time.time()
    script = (
        "import json,sys\n"
        "from get_shifts_api import get_shifts_sync\n"
        "results = get_shifts_sync([sys.argv[1]])\n"
        "sys.stdout.write(json.dumps(list(results or [])))\n"
    )
    outcome = _bounded_command(
        [sys.executable, "-B", "-c", script, smiles],
        timeout_s,
        env=os.environ.copy(),
        cwd=str(REPO),
    )
    payload = None
    error_name = None
    status = None
    if outcome["killed"]:
        error_name = "TimeoutError"
    elif outcome["returncode"] == 0:
        try:
            payload = json.loads((outcome["stdout"] or b"").decode("utf-8"))
            status = 200
        except (UnicodeError, json.JSONDecodeError):
            error_name = "JSONDecodeError"
    else:
        error_name = "CalledProcessError"
    return {
        "http_status": status,
        "error_name": error_name,
        "parsed": payload is not None,
        "payload": payload,
        "raw": json.dumps(_redact(payload), ensure_ascii=False).encode("utf-8") if payload is not None else b"",
        "started_at": started,
        "ended_at": time.time(),
        "timeout_s": timeout_s,
        "pairing": "canonical_identity",
        "killed": outcome["killed"],
    }


def fill_selected_cache(
    rows: Sequence[Mapping[str, Any]],
    legacy_cache: Mapping[str, Any] | None,
    transport: Callable[[str, float], Mapping[str, Any]],
    *,
    clock: RunClock,
    canonical: Callable[[str], str | None] | None,
    out_dir: Path,
    max_attempts_per_candidate: int = 2,
    max_attempts_total: int = 32,
    concurrency: int = 4,
    request_timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Copy a valid legacy hit or request the existing service. Do not score a subset."""
    out_dir = Path(out_dir)
    response_dir = out_dir / "predictor_responses"
    response_dir.mkdir(parents=True, exist_ok=True)
    index = first_wins_index(legacy_cache or {}, canonical) if legacy_cache else {}
    cache: dict[str, dict[str, Any]] = {}
    requests: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    pending: list[tuple[str, Mapping[str, Any], int]] = []
    legacy_hits = 0
    seen_raw: set[str] = set()
    for row in rows:
        smiles = row["task"]["candidate_smiles"]
        if smiles in seen_raw:
            continue
        seen_raw.add(smiles)
        found, via = lookup_cached_prediction(smiles, legacy_cache or {}, canonical, index)
        status = classify_prediction(found, row["task"])
        if status == "success":
            _store_prediction(cache, smiles, row["task"], found)
            legacy_hits += 1
            requests.append({
                "candidate_smiles": smiles,
                "source": "legacy_cache",
                "lookup": via,
                "peak_status": status,
                "network": False,
            })
        else:
            pending.append((smiles, row["task"], 0))
    total_attempts = 0
    version = "unknown"

    def _one(item: tuple[str, Mapping[str, Any], int]) -> dict[str, Any]:
        smiles, task, used = item
        remaining = clock.remaining()
        if remaining <= 0:
            return {
                "candidate_smiles": smiles,
                "task": task,
                "used": used,
                "peaks": {"ok": False, "c_peaks": [], "h_peaks": []},
                "peak_status": "missing",
                "identity_error": None,
                "http_status": None,
                "error_name": "TimeoutError",
                "parsed": False,
                "reported_version": None,
                "deadline": True,
            }
        timeout_s = min(float(request_timeout_s), remaining)
        request_id = uuid.uuid4().hex
        started = time.time()
        try:
            result = dict(transport(smiles, timeout_s))
        except Exception as exc:
            result = {"http_status": None, "error_name": type(exc).__name__, "parsed": False, "payload": None, "raw": b""}
        raw = result.get("raw") or b""
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        response_path = response_dir / f"{request_id}.json"
        payload = result.get("payload")
        response_path.write_bytes(raw if raw else b"")
        bound, identity_error = (None, "unparsed")
        peaks = {"ok": False, "c_peaks": [], "h_peaks": []}
        if result.get("parsed") and identity_error:
            bound, identity_error = response_identity(payload, smiles, canonical or (lambda _value: None))
            if bound is not None and identity_error is None:
                peaks = peaks_from_payload(bound)
                for key in ("version", "model_version", "backend_version", "deployment"):
                    if isinstance(bound, dict) and isinstance(bound.get(key), str):
                        result["reported_version"] = bound[key]
                        break
        peak_status = classify_prediction(peaks if peaks.get("ok") is True else peaks, task)
        if peaks.get("ok") is not True and peak_status == "success":
            peak_status = "ok_false"
        record = {
            "request_id": request_id,
            "candidate_smiles": smiles,
            "canonical_smiles": None if canonical is None else canonical(smiles),
            "attempt": used + 1,
            "params": {"solvent": "CDCl3", "mhz_h": 400.0, "plot": False, "return_image": "none"},
            "started_at": result.get("started_at", started),
            "ended_at": result.get("ended_at", time.time()),
            "http_status": result.get("http_status"),
            "error_name": result.get("error_name"),
            "identity_error": identity_error,
            "peak_status": peak_status,
            "response_sha256": hashlib.sha256(raw).hexdigest(),
            "response_path": str(response_path),
            "reported_version": result.get("reported_version"),
            "network": True,
        }
        _append_jsonl(out_dir / "predictor_requests.jsonl", record)
        record["peaks"] = peaks
        record["task"] = task
        record["used"] = used
        record["parsed"] = bool(result.get("parsed"))
        return record

    deadline_exceeded = False

    def _bounded_wave(wave: Sequence[tuple[str, Mapping[str, Any], int]]) -> list[dict[str, Any]]:
        nonlocal deadline_exceeded
        records: list[Any] = [None] * len(wave)
        errors: list[BaseException] = []

        def _target(index: int, item: tuple[str, Mapping[str, Any], int]) -> None:
            try:
                records[index] = _one(item)
            except Exception as exc:
                errors.append(exc)

        threads = []
        for index, item in enumerate(wave):
            thread = threading.Thread(target=_target, args=(index, item), name=f"step03b-predict-{index}", daemon=True)
            thread.start()
            threads.append(thread)
        join_deadline = time.monotonic() + max(0.0, clock.remaining())
        for thread in threads:
            thread.join(timeout=max(0.0, join_deadline - time.monotonic()))
        if any(thread.is_alive() for thread in threads) or clock.expired():
            deadline_exceeded = True
        if errors and not deadline_exceeded:
            raise errors[0]
        completed = []
        for index, item in enumerate(wave):
            if records[index] is not None:
                completed.append(records[index])
                continue
            smiles, task, used = item
            completed.append({
                "candidate_smiles": smiles,
                "task": task,
                "used": used,
                "peaks": {"ok": False, "c_peaks": [], "h_peaks": []},
                "peak_status": "missing",
                "identity_error": None,
                "http_status": None,
                "error_name": "TimeoutError",
                "parsed": False,
                "reported_version": None,
                "deadline": True,
            })
        return completed

    while pending and total_attempts < max_attempts_total and not clock.expired():
        wave = pending[:concurrency]
        pending = pending[concurrency:]
        records = _bounded_wave(wave)
        for record in records:
            if record.get("deadline"):
                pending.append((record["candidate_smiles"], record["task"], record["used"]))
                continue
            total_attempts += 1
            requests.append({key: value for key, value in record.items() if key not in {"peaks", "task", "used"}})
            if record.get("reported_version") and version == "unknown":
                version = str(record["reported_version"])
            status = record["peak_status"]
            conflict = record["identity_error"] in {"identity_conflict", "batch_identity_conflict"}
            if status == "success" and record["identity_error"] is None:
                _store_prediction(cache, record["candidate_smiles"], record["task"], record["peaks"])
                continue
            if retry_allowed(
                attempts_already_used=record["used"],
                http_status=record["http_status"],
                error_name=record["error_name"],
                identity_conflict=conflict,
                parsed=bool(record.get("parsed")),
                peak_status=status,
            ) and record["used"] + 1 < max_attempts_per_candidate and total_attempts < max_attempts_total:
                pending.append((record["candidate_smiles"], record["task"], record["used"] + 1))
            else:
                failures.append({
                    "candidate_smiles": record["candidate_smiles"],
                    "peak_status": status,
                    "identity_error": record["identity_error"],
                    "http_status": record["http_status"],
                    "error_name": record["error_name"],
                })
        if deadline_exceeded:
            break
    required = []
    seen_required: set[str] = set()
    for row in rows:
        smiles = row["task"]["candidate_smiles"]
        if smiles in seen_required:
            continue
        seen_required.add(smiles)
        status = classify_prediction(cache.get(smiles), row["task"])
        required.append({"candidate_smiles": smiles, "status": status, "record_id": row["record_id"]})
    canonical_ids = []
    for smiles in seen_required:
        key = None if canonical is None else canonical(smiles)
        canonical_ids.append(key or smiles)
    ready = all(item["status"] == "success" for item in required) and not failures and not pending
    return {
        "ready": ready,
        "cache": cache if ready else {},
        "required": required,
        "failures": failures,
        "pending": [item[0] for item in pending],
        "legacy_hits": legacy_hits,
        "network_requests": total_attempts,
        "attempts": requests,
        "backend_version": version,
        "unique_candidate_strings": len(seen_required),
        "unique_canonical_strings": len(set(canonical_ids)),
        "deadline_exceeded": deadline_exceeded or clock.expired(),
    }


def cache_coverage(rows: Sequence[Mapping[str, Any]], cache: Mapping[str, Any], canonical) -> dict[str, Any]:
    required = []
    index = first_wins_index(cache, canonical)
    for row in rows:
        prediction, via = lookup_cached_prediction(row["task"]["candidate_smiles"], cache, canonical, index)
        required.append({
            "record_id": row["record_id"],
            "status": classify_prediction(prediction, row["task"]),
            "lookup": via,
        })
    return {
        "ready": all(item["status"] == "success" for item in required) and len(required) == len(rows),
        "rows": required,
        "network_requests": 0,
    }


def publication_decision(
    *,
    expected: int,
    terminals: Sequence[Mapping[str, Any]],
    unscheduled: Sequence[str],
    integrity: bool,
    unclassified: bool,
    load_failed: bool,
    cache_ready: bool,
    asset_ok: bool,
) -> dict[str, Any]:
    """A complete terminal set is only eligible for the evaluator. It is not a score."""
    if not asset_ok:
        status = "runtime_failed"
    elif not cache_ready:
        status = "cache_not_ready"
    elif load_failed:
        status = "runtime_failed"
    elif unscheduled and integrity:
        status = "incomplete_integrity"
    elif unscheduled and unclassified:
        status = "incomplete_unclassified"
    elif unscheduled:
        status = "incomplete_deadline"
    elif integrity:
        status = "incomplete_integrity"
    elif unclassified:
        status = "incomplete_unclassified"
    elif len(terminals) != expected:
        status = "incomplete_deadline"
    else:
        status = "eligible_for_evaluation"
    return {
        "status": status,
        "score_published": False,
        "smoke_complete": False,
        "eligible_for_evaluation": status == "eligible_for_evaluation",
        "unscheduled": list(unscheduled),
        "terminal_count": len(terminals),
    }


def retain_started(records: Sequence[Mapping[str, Any]], started_ids: set[str]) -> dict[str, Any]:
    unscheduled = [row["record_id"] for row in records if row["record_id"] not in started_ids]
    return {"started": sorted(started_ids), "unscheduled": unscheduled, "fabricated_timeouts": []}


def enforce_item_timeout(process: subprocess.Popen, timeout_s: float, clock: Callable[[], float] | None = None) -> dict[str, Any]:
    """Kill the owned process group. future.result(timeout) is not used."""
    now = time.monotonic if clock is None else clock
    deadline = now() + timeout_s
    while process.poll() is None:
        if now() >= deadline:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
            return {"terminated": True, "returncode": process.returncode, "reason": "timeout"}
        time.sleep(0.02)
    return {"terminated": False, "returncode": process.returncode, "reason": "exited"}


def observation_sha256(task: Mapping[str, Any]) -> str:
    """Hash the user text make_messages actually builds. Do not copy a manifest field."""
    if str(OA_ROOT) not in sys.path:
        sys.path.insert(0, str(OA_ROOT))
    from recipe.nmr_matching_agent.standalone_infer_matching import make_messages

    messages = make_messages(dict(task))
    user = next(item["content"] for item in messages if item["role"] == "user")
    return _sha_bytes(user)


def _read_inputs(path: Path) -> tuple[list[Any], list[dict[str, str]]]:
    return read_jsonl_strict(path)


def _derive_dataset(config: Mapping[str, Any], selected: Sequence[Mapping[str, Any]], directory: Path) -> dict[str, Any]:
    source = FROZEN_DIR / "search-dev"
    manifest = load_json(source / "dataset_manifest.json")
    by_id = {row["record_id"]: row for row in manifest["records"]}
    records = []
    for item in selected:
        source_row = by_id.get(item["record_id"])
        if source_row is None:
            raise SystemExit(f"selected record is absent from the frozen manifest: {item['record_id']}")
        task = source_row["task"]
        _normalized, digest, errors = validate_task(task)
        if errors or digest is None:
            raise SystemExit(f"selected task failed validation: {item['record_id']}")
        records.append({
            "record_id": item["record_id"],
            "task": task,
            "task_sha256": digest,
            "gold_label": source_row["gold_label"],
            "source_group_id": source_row["source_group_id"],
            "parent_gt_smiles": source_row["parent_gt_smiles"],
            "difficulty": source_row.get("difficulty"),
            "ambiguity": source_row.get("ambiguity"),
        })
    dataset_id = "step_03b.smoke.v1"
    draft = {
        "schema_version": DATASET_SCHEMA,
        "dataset_id": dataset_id,
        "source_group_definition": manifest["source_group_definition"],
        "records": records,
    }
    prepared, errors = prepare_dataset(draft, directory / "dataset_manifest.json", verify_hash=False)
    if prepared is None:
        raise SystemExit("smoke dataset was rejected: " + json.dumps(errors))
    draft["content_sha256"] = prepared["content_sha256"]
    dump_json(directory / "dataset_manifest.json", draft)
    prepared, errors = prepare_dataset(load_json(directory / "dataset_manifest.json"), directory / "dataset_manifest.json")
    if prepared is None:
        raise SystemExit("smoke dataset hash did not round-trip: " + json.dumps(errors))
    gold = {
        "schema_version": GOLD_SCHEMA,
        "dataset_id": dataset_id,
        "records": [
            {
                "record_id": row["record_id"],
                "gold_label": row["gold_label"],
                "parent_gt_smiles": row["parent_gt_smiles"],
                "source_group_id": row["source_group_id"],
            }
            for row in records
        ],
    }
    gold_sha, gold_errors = check_gold_sidecar(gold, prepared, verify_hash=False)
    if gold_errors or gold_sha is None:
        raise SystemExit("smoke gold was rejected: " + json.dumps(gold_errors))
    gold["content_sha256"] = gold_sha
    dump_json(directory / "gold_sidecar.json", gold)
    _checked, gold_errors = check_gold_sidecar(load_json(directory / "gold_sidecar.json"), prepared)
    if gold_errors:
        raise SystemExit("smoke gold hash did not round-trip: " + json.dumps(gold_errors))
    lines = []
    binding = {}
    for item, row in zip(selected, records):
        payload = {"pair_id": item["pair_id"], "record_id": item["record_id"], "task": row["task"]}
        lines.append(canonical_json(payload))
        binding[str(item["pair_id"])] = item["record_id"]
    (directory / "model_inputs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    dump_json(directory / "pair_to_record.json", {"pair_to_record": binding, "ordered": [
        {"pair_id": item["pair_id"], "record_id": item["record_id"], "selection_rank": item["selection_rank"]}
        for item in selected
    ]})
    parent_config = load_json(source / "config.json")
    if parent_config.get("schema_version") != CONFIG_SCHEMA:
        raise SystemExit("frozen evaluator config schema changed")
    dump_json(directory / "config.json", parent_config)
    parsed = load_config(load_json(directory / "config.json"))
    return {
        "dataset_id": dataset_id,
        "prepared": prepared,
        "gold_sha256": gold_sha,
        "config": parsed,
        "records": records,
        "binding": binding,
    }


def prepare(config_path: Path, out: Path) -> dict[str, Any]:
    config = load_approved_config(config_path)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run_started.json").exists():
        raise SystemExit("refusing to prepare over a started run")
    source_inputs = FROZEN_DIR / "search-dev" / "model_inputs.jsonl"
    source_sha = file_sha256(source_inputs)
    if source_sha != config["selection"]["source_sha256"]:
        raise SystemExit(f"model_inputs hash {source_sha} does not match the approved config")
    rows, errors = _read_inputs(source_inputs)
    if errors:
        raise SystemExit("frozen model_inputs failed strict JSON: " + json.dumps(errors))
    selected = select_rows(rows, domain=config["selection"]["domain"], n=int(config["selection"]["n"]))
    selection_errors = verify_selection(selected, config)
    if selection_errors:
        dump_json(out / "selection.json", {"ok": False, "errors": selection_errors, "selected": selected})
        raise SystemExit("selection does not match the approved identities")
    bound = _derive_dataset(config, selected, out)
    envelopes = [job_envelope(item, "prepare-not-a-run") for item in selected]
    dump_json(config_path if False else out / "approved_config.json", config)
    effective = {
        "approved_config_sha256": file_sha256(config_path),
        "dataset_id": bound["dataset_id"],
        "dataset_content_sha256": bound["prepared"]["content_sha256"],
        "gold_sidecar_sha256": bound["gold_sha256"],
        "evaluator_config_sha256": bound["config"]["content_sha256"],
        "selection_sha256": config["selection"]["ordered_record_ids_sha256"],
        "gpu": config["gpu"],
        "budgets": config["budgets"],
        "model": {"path": config["model"]["path"], "profile": A0_PROFILE, "generation": config["model"]["generation"]},
        "predictor": config["predictor"],
        "predictor_observed": describe_predictor(),
    }
    dump_json(out / "effective_config.json", effective)
    dump_json(out / "selection.json", {
        "ok": True,
        "domain": DOMAIN,
        "algorithm": config["selection"]["algorithm"],
        "source_sha256": source_sha,
        "parent_logical_data_sha256": LOGICAL_DATA_SHA256,
        "ordered_record_ids_sha256": ordered_id_sha256([row["record_id"] for row in selected]),
        "records": [
            {key: row[key] for key in ("selection_rank", "selection_sha256", "pair_id", "record_id", "worker_slot")}
            for row in selected
        ],
        "parent_map": {row["record_id"]: row["record_id"] for row in selected},
        "uses_gold": False,
        "uses_cache_hits": False,
    })
    dump_json(out / "worker_envelopes_preview.json", {
        "note": "Identity preview. The run writes the real run_id. These objects are not gold views.",
        "envelopes": envelopes,
    })
    dump_json(out / "source_manifest.json", _source_manifest())
    dump_json(out / "worktree_preservation.json", preservation_report())
    dump_json(out / "status.json", {
        "status": "prepared_not_run",
        "real_inference_ready": False,
        "run_executed": False,
        "smoke_complete": False,
        "model_loaded": False,
        "cache_prepared": False,
    })
    return {"ok": True, "directory": str(out), "records": len(selected), "model_loaded": False, "predictor_called": False}


def _source_manifest() -> dict[str, Any]:
    paths = [REPO / relative for relative in REGISTERED_PATHS]
    paths.extend([
        REPO / "scripts" / "rsi" / "step_03a_execute.py",
        REPO / "scripts" / "rsi" / "step_03a_predictor.py",
        CLIENT_PATH,
        OA_ROOT / "recipe" / "nmr_matching_agent" / "standalone_infer_matching.py",
    ])
    return {
        "files": [{"path": str(path), "sha256": file_sha256(path)} for path in paths if path.is_file()],
        "specmaster_head": _git_head(REPO),
        "open_agentrl_head": _git_head(OA_ROOT),
        "host": socket.gethostname(),
    }


def _git_head(repo: Path) -> str:
    completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, text=True, capture_output=True)
    return completed.stdout.strip()


def _registered_clean() -> list[str]:
    completed = subprocess.run(
        ["git", "status", "--porcelain", "--", *REGISTERED_PATHS],
        cwd=REPO,
        text=True,
        capture_output=True,
    )
    return [line for line in completed.stdout.splitlines() if line.strip()]


def _hash_checked(path: Path, clock: RunClock) -> tuple[str | None, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            if clock.expired():
                return None, size
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _asset_preflight(clock: RunClock, directory: Path) -> dict[str, Any]:
    files = []
    ok = True
    for name, recorded in RECORDED_WEIGHTS.items():
        path = A0_ROOT / name
        if not path.is_file() or path.stat().st_size != recorded["bytes"]:
            ok = False
            files.append({"name": name, "status": "size_mismatch", "bytes": None if not path.is_file() else path.stat().st_size})
            continue
        if name.startswith("model-") and name.endswith(".safetensors"):
            digest, size = _hash_checked(path, clock)
        else:
            digest, size = file_sha256(path), path.stat().st_size
        match = digest == recorded["sha256"] and size == recorded["bytes"]
        ok = ok and match and digest is not None
        files.append({"name": name, "sha256": digest, "bytes": size, "match": match})
        if clock.expired():
            ok = False
            break
    runtime = [{"path": str(path), "sha256": file_sha256(path)} for path in RUNTIME_FILES if path.is_file()]
    report = {
        "ok": ok,
        "root": str(A0_ROOT),
        "checkpoint_61_rehashed": False,
        "tensor_count_cited": 707,
        "files": files,
        "runtime_files": runtime,
    }
    dump_json(directory / "asset_manifest.json", report)
    return report


def _gpu_inventory() -> list[dict[str, str]]:
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used", "--format=csv,noheader"],
        text=True,
        capture_output=True,
        check=False,
    )
    rows = []
    for line in completed.stdout.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) >= 5:
            rows.append({
                "index": parts[0],
                "uuid": parts[1],
                "name": parts[2],
                "memory_total": parts[3],
                "memory_used": parts[4],
            })
    return rows


def _write_frozen_cache(directory: Path, cache: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    path = directory / "smoke_prediction_cache.json"
    path.write_text(json.dumps(cache, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    digest = file_sha256(path)
    os.chmod(path, 0o444)
    manifest = {
        "frozen": True,
        "path": str(path),
        "sha256": digest,
        "bytes": path.stat().st_size,
        "entries": len(cache),
        "legacy_cache_path": str(PREDICTION_CACHE),
        "legacy_cache_sha256": file_sha256(PREDICTION_CACHE),
        "legacy_cache_unchanged": file_sha256(PREDICTION_CACHE) == LEGACY_CACHE_SHA,
        **dict(meta),
    }
    dump_json(directory / "cache_manifest.json", manifest)
    return manifest


def run_owned_worker(command: list[str], env: dict[str, str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(
        command,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        cwd=str(REPO),
    )


def _wait_ready(slot_dir: Path, process: subprocess.Popen, clock: RunClock) -> dict[str, Any] | None:
    ready_path = slot_dir / "ready.json"
    while process.poll() is None and not clock.expired():
        if ready_path.is_file():
            return load_json(ready_path)
        time.sleep(0.5)
    if ready_path.is_file():
        return load_json(ready_path)
    return None


def wait_for_item_result(process: subprocess.Popen, result_path: Path, timeout_s: float) -> dict[str, Any]:
    """Wait for this row's result file. Kill the process group only after the item budget."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if result_path.is_file():
            return {"terminated": False, "reason": "result", "returncode": process.poll()}
        if process.poll() is not None:
            if result_path.is_file():
                return {"terminated": False, "reason": "exited", "returncode": process.returncode}
            return {"terminated": False, "reason": "crashed", "returncode": process.returncode}
        time.sleep(0.05)
    if result_path.is_file():
        return {"terminated": False, "reason": "result", "returncode": process.poll()}
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    if result_path.is_file():
        return {"terminated": True, "reason": "completed_during_kill", "returncode": process.poll()}
    return {"terminated": True, "reason": "timeout", "returncode": process.poll()}


def _dispatch_item(slot_dir: Path, envelope: Mapping[str, Any], process: subprocess.Popen, timeout_s: float, rank: int) -> dict[str, Any]:
    assign = slot_dir / f"assign_{rank}.json"
    result_path = slot_dir / f"result_{rank}.json"
    _dump_atomic(assign, envelope)
    started = time.monotonic()
    outcome = wait_for_item_result(process, result_path, timeout_s)
    elapsed = time.monotonic() - started
    if result_path.is_file():
        result = load_json(result_path)
        result["watchdog"] = outcome
        result["elapsed_seconds"] = result.get("elapsed_seconds", elapsed)
        return result
    result = {
        "pair_id": envelope["pair_id"],
        "record_id": envelope["record_id"],
        "run_id": envelope["run_id"],
        "fail_reason": "timeout" if outcome["reason"] == "timeout" else None,
        "classified": outcome["reason"] == "timeout",
        "unclassified": outcome["reason"] != "timeout",
        "integrity": False,
        "raw_final_text": None,
        "observed_task_sha256": None,
        "reconstructed_answer": None,
        "tool_execute_attempts": None,
        "elapsed_seconds": elapsed,
        "tokens": None,
        "watchdog": outcome,
        "events_path": str(slot_dir / f"events_{rank}.jsonl"),
    }
    _dump_atomic(result_path, result)
    return result


def _prediction_from_terminal(result: Mapping[str, Any], run_id: str) -> dict[str, Any] | None:
    if result.get("integrity") or result.get("unclassified"):
        return None
    if result.get("fail_reason") is None and result.get("raw_final_text") is None:
        return None
    row = standalone_prediction(
        pair_id=result["pair_id"],
        record_id=result["record_id"],
        run_id=run_id,
        raw_final_text=result.get("raw_final_text"),
        fail_reason=result.get("fail_reason"),
        observed_task_sha256=result.get("observed_task_sha256"),
        reconstructed_answer=result.get("reconstructed_answer"),
        tool_calls=result.get("tool_execute_attempts"),
        elapsed_seconds=result.get("elapsed_seconds"),
    )
    if result.get("tokens") is not None:
        row.setdefault("cost", {})["tokens"] = result["tokens"]
    return row


def _fail(errors: list[dict[str, str]], code: str, detail: str) -> None:
    errors.append({"code": code, "detail": detail})


def verify_run_binding(config: Mapping[str, Any], config_path: Path, out: Path) -> dict[str, Any]:
    """Re-check the prepared copy before any request or weight load. Do not repair it."""
    out = Path(out)
    config_path = Path(config_path)
    errors: list[dict[str, str]] = []
    source_sha = None
    dataset_sha = None
    gold_sha = None
    config_sha = None
    approved_sha = None
    try:
        approved = load_json(out / "approved_config.json")
    except Exception as exc:
        approved = None
        _fail(errors, "approved_config_unreadable", f"{type(exc).__name__}: {exc}")
    if approved is not None and canonical_json(approved) != canonical_json(config):
        _fail(errors, "approved_config_mismatch", "run config does not match the prepared copy")
    try:
        effective = load_json(out / "effective_config.json")
    except Exception as exc:
        effective = {}
        _fail(errors, "effective_config_unreadable", f"{type(exc).__name__}: {exc}")
    try:
        approved_sha = file_sha256(config_path)
    except Exception as exc:
        _fail(errors, "approved_config_hash_unreadable", f"{type(exc).__name__}: {exc}")
    if approved_sha is not None and effective.get("approved_config_sha256") != approved_sha:
        _fail(errors, "approved_config_hash_mismatch", "config file hash does not match the prepared summary")
    source = FROZEN_DIR / "search-dev" / "model_inputs.jsonl"
    try:
        source_sha = file_sha256(source)
    except Exception as exc:
        _fail(errors, "source_unreadable", f"{type(exc).__name__}: {exc}")
    if source_sha is not None and source_sha != config["selection"]["source_sha256"]:
        _fail(errors, "source_hash_mismatch", source_sha)
    try:
        selection = load_json(out / "selection.json")
    except Exception as exc:
        selection = {"records": []}
        _fail(errors, "selection_unreadable", f"{type(exc).__name__}: {exc}")
    expected = list(config["selection"]["expected_records"])
    got = list(selection.get("records") or [])
    if len(got) != len(expected) or len(got) != int(config["selection"]["n"]):
        _fail(errors, "selection_count", f"{len(got)} != {len(expected)}")
    else:
        seen_ids: set[str] = set()
        for index, (row, want) in enumerate(zip(got, expected)):
            record_id = row.get("record_id")
            if record_id in seen_ids:
                _fail(errors, "duplicate_selection", str(record_id))
            if isinstance(record_id, str):
                seen_ids.add(record_id)
            for key in ("record_id", "pair_id", "selection_rank", "worker_slot", "selection_sha256"):
                if row.get(key) != want.get(key):
                    _fail(errors, "selection_identity", f"{index}:{key}")
                    break
    if selection.get("ordered_record_ids_sha256") != config["selection"]["ordered_record_ids_sha256"]:
        _fail(errors, "selection_hash", "ordered record hash changed")
    elif got and ordered_id_sha256([row.get("record_id", "") for row in got]) != config["selection"]["ordered_record_ids_sha256"]:
        _fail(errors, "selection_hash", "recomputed ordered record hash changed")
    prepared = None
    try:
        manifest = load_json(out / "dataset_manifest.json")
        prepared, prepare_errors = prepare_dataset(manifest, out / "dataset_manifest.json")
        if prepare_errors or prepared is None:
            _fail(errors, "dataset_rejected", json.dumps(prepare_errors, ensure_ascii=False))
        else:
            dataset_sha = prepared["content_sha256"]
            if dataset_sha != effective.get("dataset_content_sha256") or manifest.get("content_sha256") != dataset_sha:
                _fail(errors, "dataset_hash_mismatch", str(dataset_sha))
    except Exception as exc:
        _fail(errors, "dataset_unreadable", f"{type(exc).__name__}: {exc}")
    if prepared is not None:
        try:
            gold = load_json(out / "gold_sidecar.json")
            gold_sha, gold_errors = check_gold_sidecar(gold, prepared)
            if gold_errors or gold_sha != effective.get("gold_sidecar_sha256"):
                _fail(errors, "gold_rejected", json.dumps(gold_errors, ensure_ascii=False) if gold_errors else "hash")
        except Exception as exc:
            _fail(errors, "gold_unreadable", f"{type(exc).__name__}: {exc}")
    try:
        parsed = load_config(load_json(out / "config.json"))
        config_sha = parsed["content_sha256"]
        if config_sha != effective.get("evaluator_config_sha256"):
            _fail(errors, "config_hash_mismatch", config_sha)
    except Exception as exc:
        _fail(errors, "config_rejected", f"{type(exc).__name__}: {exc}")
    try:
        rows, input_errors = read_jsonl_strict(out / "model_inputs.jsonl")
    except Exception as exc:
        rows, input_errors = [], [{"code": "model_inputs_unreadable", "detail": f"{type(exc).__name__}: {exc}"}]
    if input_errors:
        _fail(errors, "model_inputs_rejected", json.dumps(input_errors, ensure_ascii=False))
        rows = []
    if prepared is not None and not input_errors:
        by_id: dict[str, Mapping[str, Any]] = {}
        for record in manifest["records"]:
            record_id = record.get("record_id")
            if record_id in by_id:
                _fail(errors, "duplicate_manifest_record", str(record_id))
            elif isinstance(record_id, str):
                by_id[record_id] = record
        if len(rows) != len(manifest["records"]):
            _fail(errors, "model_inputs_count", f"{len(rows)} != {len(manifest['records'])}")
        selection_by_id = {}
        for row in got:
            record_id = row.get("record_id")
            if isinstance(record_id, str) and record_id not in selection_by_id:
                selection_by_id[record_id] = row
        seen: set[str] = set()
        for row in rows:
            try:
                pair = require_pair_id(row.get("pair_id"))
                record_id = require_record_id(row.get("record_id"))
            except Exception as exc:
                _fail(errors, "identity_rejected", f"{type(exc).__name__}: {exc}")
                continue
            if record_id in seen:
                _fail(errors, "duplicate_model_input", record_id)
                continue
            seen.add(record_id)
            source_row = by_id.get(record_id)
            if source_row is None:
                _fail(errors, "missing_manifest_row", record_id)
                continue
            if row.get("task") != source_row.get("task"):
                _fail(errors, "task_mismatch", record_id)
            _normalized, digest, task_errors = validate_task(source_row["task"])
            if task_errors or digest != source_row.get("task_sha256"):
                _fail(errors, "task_hash_mismatch", record_id)
            meta = selection_by_id.get(record_id)
            if meta is None or meta.get("pair_id") != pair:
                _fail(errors, "pair_mapping_mismatch", record_id)
        for record_id in by_id:
            if record_id not in seen:
                _fail(errors, "missing_model_input", record_id)
    try:
        legacy_sha = file_sha256(PREDICTION_CACHE)
    except Exception as exc:
        legacy_sha = None
        _fail(errors, "legacy_cache_unreadable", f"{type(exc).__name__}: {exc}")
    try:
        client_sha = file_sha256(CLIENT_PATH)
    except Exception as exc:
        client_sha = None
        _fail(errors, "client_unreadable", f"{type(exc).__name__}: {exc}")
    if client_sha is not None and client_sha != EXPECTED_CLIENT_SHA:
        _fail(errors, "client_hash_mismatch", client_sha)
    if legacy_sha is not None and legacy_sha != LEGACY_CACHE_SHA:
        _fail(errors, "legacy_cache_hash_mismatch", legacy_sha)
    return {
        "ok": not errors,
        "errors": errors,
        "dependencies": {
            "source_model_inputs_sha256": source_sha,
            "selection_sha256": config["selection"]["ordered_record_ids_sha256"],
            "dataset_content_sha256": dataset_sha,
            "gold_sidecar_sha256": gold_sha if gold_sha is not None else effective.get("gold_sidecar_sha256"),
            "evaluator_config_sha256": config_sha,
            "approved_config_sha256": approved_sha,
            "legacy_cache_sha256": legacy_sha,
            "predictor_client_sha256": client_sha,
            "code_commit": _git_head(REPO),
        },
    }


def _accept_evaluation(out: Path, *, exit_code: int, expected: Mapping[str, Any]) -> dict[str, Any]:
    """The evaluator's exit code and report decide publication. A terminal count does not."""
    base = {"score_published": False, "smoke_complete": False, "metrics_status": None, "primary_value": None}
    report_path = Path(out) / "evaluation_report.json"
    if not report_path.is_file():
        reason = "report_missing" if exit_code == 0 else "evaluator_nonzero_without_report"
        return {**base, "status": "evaluation_failed", "reason": reason}
    try:
        report = load_json(report_path)
    except Exception as exc:
        return {**base, "status": "evaluation_failed", "reason": f"report_unreadable:{type(exc).__name__}"}
    if not isinstance(report, dict):
        return {**base, "status": "evaluation_failed", "reason": "report_not_object"}
    integrity = report.get("integrity") if isinstance(report.get("integrity"), dict) else {}
    integrity_status = integrity.get("status")
    if integrity_status == "failed":
        return {**base, "status": "incomplete_integrity", "reason": "integrity_failed"}
    bindings_ok = (
        report.get("dataset_content_sha256") == expected.get("dataset_content_sha256")
        and report.get("config_sha256") == expected.get("config_sha256")
        and report.get("run_id") == expected.get("run_id")
    )
    if exit_code != 0 or integrity_status not in {"passed", "legacy_diagnostic"} or not bindings_ok:
        reason = "report_binding_mismatch" if not bindings_ok else "evaluator_nonzero"
        return {**base, "status": "evaluation_failed", "reason": reason}
    return {
        "status": "prepared_pending_independent_review",
        "score_published": report.get("formal_primary_published") is True,
        "smoke_complete": True,
        "reason": "evaluation_accepted",
        "metrics_status": report.get("metrics_status"),
        "primary_value": report.get("primary_value"),
    }


def recover_generation_evidence(events_path: Path) -> dict[str, Any]:
    """Read assistant text from the event file. Unobserved token counts stay null."""
    texts: list[str] = []
    tool_events: list[dict[str, Any]] = []
    starts = 0
    ends = 0
    complete: list[int] = []
    path = Path(events_path)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            stage = event.get("stage")
            if stage == "model_generate_start":
                starts += 1
            elif stage == "model_generate_end":
                ends += 1
                new_tokens = event.get("new_tokens")
                if isinstance(new_tokens, int) and not isinstance(new_tokens, bool):
                    complete.append(new_tokens)
                if isinstance(event.get("raw_assistant_text"), str):
                    texts.append(event["raw_assistant_text"])
            elif stage in {"tool_execute_start", "tool_execute_end"}:
                tool_events.append({
                    "stage": stage,
                    "name": event.get("name"),
                    "arguments": event.get("arguments"),
                    "response_text": event.get("response_text"),
                })
    observed = starts > 0 and starts == ends == len(complete)
    return {
        "raw_assistant_texts": texts,
        "tool_events": tool_events,
        "tokens": sum(complete) if observed else None,
        "generate_starts": starts,
        "generate_ends": ends,
    }


def generation_end_record(tokenizer: Any, output_row: Any, prompt_len: int) -> dict[str, Any]:
    """Decode the assistant text at the moment generation returns."""
    ids = output_row.tolist() if hasattr(output_row, "tolist") else list(output_row)
    text = tokenizer.decode(ids, skip_special_tokens=False)
    return {
        "stage": "model_generate_end",
        "prompt_tokens": prompt_len,
        "new_tokens": len(ids),
        "raw_assistant_text": text,
    }


def index_saved_responses(run_dir: Path) -> dict[str, Any]:
    """Re-check saved predictor files. This does not send a request or rewrite the run."""
    run_dir = Path(run_dir)
    requests = []
    for line in (run_dir / "predictor_requests.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            requests.append(json.loads(line))
    tasks = {}
    rows, input_errors = read_jsonl_strict(run_dir / "model_inputs.jsonl")
    for row in rows:
        smiles = row.get("task", {}).get("candidate_smiles")
        if isinstance(smiles, str):
            tasks[smiles] = row["task"]
    endpoint = load_json(run_dir / "predictor_endpoint.json")
    canonical = _predictor()._canonical
    indexed = []
    for request in requests:
        path = Path(request["response_path"])
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        item = {
            "candidate_smiles": request.get("candidate_smiles"),
            "attempt": request.get("attempt"),
            "http_status": request.get("http_status"),
            "response_sha256": digest,
            "recorded_response_sha256": request.get("response_sha256"),
            "sha_matches_record": digest == request.get("response_sha256"),
            "source_path": str(path),
            "params": request.get("params"),
            "started_at": request.get("started_at"),
            "ended_at": request.get("ended_at"),
        }
        if request.get("http_status") != 200:
            item["reusable"] = False
            item["body_kind"] = "non_json"
            indexed.append(item)
            continue
        try:
            payload = loads_strict(raw.decode("utf-8"))
        except Exception as exc:
            item["reusable"] = False
            item["parse_error"] = f"{type(exc).__name__}: {exc}"
            indexed.append(item)
            continue
        bound, identity_error = response_identity(payload, request["candidate_smiles"], canonical)
        peaks = peaks_from_payload(bound) if isinstance(bound, Mapping) and identity_error is None else None
        task = tasks.get(request["candidate_smiles"])
        peak_status = classify_prediction(peaks, task) if task is not None else "missing_task"
        params = request.get("params") or {}
        conditions_ok = (
            isinstance(payload, dict)
            and payload.get("solvent") == "CDCl3"
            and payload.get("mhz_h") == 400.0
            and params.get("solvent") == "CDCl3"
            and params.get("mhz_h") == 400.0
        )
        item.update({
            "identity_error": identity_error,
            "peak_status": peak_status,
            "conditions_ok": conditions_ok,
            "client_sha256": endpoint.get("client_sha256"),
            "client_sha_matches_approved": endpoint.get("client_sha256") == EXPECTED_CLIENT_SHA,
            "reusable": bool(
                identity_error is None
                and peak_status == "success"
                and conditions_ok
                and digest == request.get("response_sha256")
                and endpoint.get("client_sha256") == EXPECTED_CLIENT_SHA
            ),
        })
        indexed.append(item)
    by_candidate: dict[str, list[dict[str, Any]]] = {}
    for item in indexed:
        by_candidate.setdefault(item["candidate_smiles"], []).append(item)
    reusable = sorted(smiles for smiles, items in by_candidate.items() if any(item.get("reusable") for item in items))
    unresolved = sorted(smiles for smiles, items in by_candidate.items() if not any(item.get("reusable") for item in items))
    return {
        "run_dir": str(run_dir),
        "requests": len(requests),
        "model_input_errors": input_errors,
        "responses": indexed,
        "reusable_candidates": reusable,
        "unresolved_candidates": unresolved,
        "frozen_complete_cache": False,
        "requests_sent": 0,
    }


def _fail(errors: list[dict[str, str]], code: str, detail: str) -> None:
    errors.append({"code": code, "detail": detail})


def verify_run_binding(config: Mapping[str, Any], config_path: Path, out: Path) -> dict[str, Any]:
    """Re-check the prepared copy before any request or weight load. Do not repair it."""
    out = Path(out)
    config_path = Path(config_path)
    errors: list[dict[str, str]] = []
    source_sha = None
    dataset_sha = None
    gold_sha = None
    config_sha = None
    approved_sha = None
    try:
        approved = load_json(out / "approved_config.json")
    except Exception as exc:
        approved = None
        _fail(errors, "approved_config_unreadable", f"{type(exc).__name__}: {exc}")
    if approved is not None and canonical_json(approved) != canonical_json(config):
        _fail(errors, "approved_config_mismatch", "run config does not match the prepared copy")
    try:
        effective = load_json(out / "effective_config.json")
    except Exception as exc:
        effective = {}
        _fail(errors, "effective_config_unreadable", f"{type(exc).__name__}: {exc}")
    try:
        approved_sha = file_sha256(config_path)
    except Exception as exc:
        _fail(errors, "approved_config_hash_unreadable", f"{type(exc).__name__}: {exc}")
    if approved_sha is not None and effective.get("approved_config_sha256") != approved_sha:
        _fail(errors, "approved_config_hash_mismatch", "config file hash does not match the prepared summary")
    source = FROZEN_DIR / "search-dev" / "model_inputs.jsonl"
    try:
        source_sha = file_sha256(source)
    except Exception as exc:
        _fail(errors, "source_unreadable", f"{type(exc).__name__}: {exc}")
    if source_sha is not None and source_sha != config["selection"]["source_sha256"]:
        _fail(errors, "source_hash_mismatch", source_sha)
    try:
        selection = load_json(out / "selection.json")
    except Exception as exc:
        selection = {"records": []}
        _fail(errors, "selection_unreadable", f"{type(exc).__name__}: {exc}")
    expected = list(config["selection"]["expected_records"])
    got = list(selection.get("records") or [])
    if len(got) != len(expected) or len(got) != int(config["selection"]["n"]):
        _fail(errors, "selection_count", f"{len(got)} != {len(expected)}")
    else:
        seen_ids: set[str] = set()
        for index, (row, want) in enumerate(zip(got, expected)):
            record_id = row.get("record_id")
            if record_id in seen_ids:
                _fail(errors, "duplicate_selection", str(record_id))
            if isinstance(record_id, str):
                seen_ids.add(record_id)
            for key in ("record_id", "pair_id", "selection_rank", "worker_slot", "selection_sha256"):
                if row.get(key) != want.get(key):
                    _fail(errors, "selection_identity", f"{index}:{key}")
                    break
    if selection.get("ordered_record_ids_sha256") != config["selection"]["ordered_record_ids_sha256"]:
        _fail(errors, "selection_hash", "ordered record hash changed")
    elif got and ordered_id_sha256([row.get("record_id", "") for row in got]) != config["selection"]["ordered_record_ids_sha256"]:
        _fail(errors, "selection_hash", "recomputed ordered record hash changed")
    prepared = None
    try:
        manifest = load_json(out / "dataset_manifest.json")
        prepared, prepare_errors = prepare_dataset(manifest, out / "dataset_manifest.json")
        if prepare_errors or prepared is None:
            _fail(errors, "dataset_rejected", json.dumps(prepare_errors, ensure_ascii=False))
        else:
            dataset_sha = prepared["content_sha256"]
            if dataset_sha != effective.get("dataset_content_sha256") or manifest.get("content_sha256") != dataset_sha:
                _fail(errors, "dataset_hash_mismatch", str(dataset_sha))
    except Exception as exc:
        _fail(errors, "dataset_unreadable", f"{type(exc).__name__}: {exc}")
    if prepared is not None:
        try:
            gold = load_json(out / "gold_sidecar.json")
            gold_sha, gold_errors = check_gold_sidecar(gold, prepared)
            if gold_errors or gold_sha != effective.get("gold_sidecar_sha256"):
                _fail(errors, "gold_rejected", json.dumps(gold_errors, ensure_ascii=False) if gold_errors else "hash")
        except Exception as exc:
            _fail(errors, "gold_unreadable", f"{type(exc).__name__}: {exc}")
    try:
        parsed = load_config(load_json(out / "config.json"))
        config_sha = parsed["content_sha256"]
        if config_sha != effective.get("evaluator_config_sha256"):
            _fail(errors, "config_hash_mismatch", config_sha)
    except Exception as exc:
        _fail(errors, "config_rejected", f"{type(exc).__name__}: {exc}")
    try:
        rows, input_errors = read_jsonl_strict(out / "model_inputs.jsonl")
    except Exception as exc:
        rows, input_errors = [], [{"code": "model_inputs_unreadable", "detail": f"{type(exc).__name__}: {exc}"}]
    if input_errors:
        _fail(errors, "model_inputs_rejected", json.dumps(input_errors, ensure_ascii=False))
        rows = []
    if prepared is not None and not input_errors:
        by_id: dict[str, Mapping[str, Any]] = {}
        for record in manifest["records"]:
            record_id = record.get("record_id")
            if record_id in by_id:
                _fail(errors, "duplicate_manifest_record", str(record_id))
            elif isinstance(record_id, str):
                by_id[record_id] = record
        if len(rows) != len(manifest["records"]):
            _fail(errors, "model_inputs_count", f"{len(rows)} != {len(manifest['records'])}")
        selection_by_id = {}
        for row in got:
            record_id = row.get("record_id")
            if isinstance(record_id, str) and record_id not in selection_by_id:
                selection_by_id[record_id] = row
        seen: set[str] = set()
        for row in rows:
            try:
                pair = require_pair_id(row.get("pair_id"))
                record_id = require_record_id(row.get("record_id"))
            except Exception as exc:
                _fail(errors, "identity_rejected", f"{type(exc).__name__}: {exc}")
                continue
            if record_id in seen:
                _fail(errors, "duplicate_model_input", record_id)
                continue
            seen.add(record_id)
            source_row = by_id.get(record_id)
            if source_row is None:
                _fail(errors, "missing_manifest_row", record_id)
                continue
            if row.get("task") != source_row.get("task"):
                _fail(errors, "task_mismatch", record_id)
            _normalized, digest, task_errors = validate_task(source_row["task"])
            if task_errors or digest != source_row.get("task_sha256"):
                _fail(errors, "task_hash_mismatch", record_id)
            meta = selection_by_id.get(record_id)
            if meta is None or meta.get("pair_id") != pair:
                _fail(errors, "pair_mapping_mismatch", record_id)
        for record_id in by_id:
            if record_id not in seen:
                _fail(errors, "missing_model_input", record_id)
    try:
        legacy_sha = file_sha256(PREDICTION_CACHE)
    except Exception as exc:
        legacy_sha = None
        _fail(errors, "legacy_cache_unreadable", f"{type(exc).__name__}: {exc}")
    try:
        client_sha = file_sha256(CLIENT_PATH)
    except Exception as exc:
        client_sha = None
        _fail(errors, "client_unreadable", f"{type(exc).__name__}: {exc}")
    if client_sha is not None and client_sha != EXPECTED_CLIENT_SHA:
        _fail(errors, "client_hash_mismatch", client_sha)
    if legacy_sha is not None and legacy_sha != LEGACY_CACHE_SHA:
        _fail(errors, "legacy_cache_hash_mismatch", legacy_sha)
    return {
        "ok": not errors,
        "errors": errors,
        "dependencies": {
            "source_model_inputs_sha256": source_sha,
            "selection_sha256": config["selection"]["ordered_record_ids_sha256"],
            "dataset_content_sha256": dataset_sha,
            "gold_sidecar_sha256": gold_sha if gold_sha is not None else effective.get("gold_sidecar_sha256"),
            "evaluator_config_sha256": config_sha,
            "approved_config_sha256": approved_sha,
            "legacy_cache_sha256": legacy_sha,
            "predictor_client_sha256": client_sha,
            "code_commit": _git_head(REPO),
        },
    }


def _accept_evaluation(out: Path, *, exit_code: int, expected: Mapping[str, Any]) -> dict[str, Any]:
    """The evaluator's exit code and report decide publication. A terminal count does not."""
    base = {"score_published": False, "smoke_complete": False, "metrics_status": None, "primary_value": None}
    report_path = Path(out) / "evaluation_report.json"
    if not report_path.is_file():
        reason = "report_missing" if exit_code == 0 else "evaluator_nonzero_without_report"
        return {**base, "status": "evaluation_failed", "reason": reason}
    try:
        report = load_json(report_path)
    except Exception as exc:
        return {**base, "status": "evaluation_failed", "reason": f"report_unreadable:{type(exc).__name__}"}
    if not isinstance(report, dict):
        return {**base, "status": "evaluation_failed", "reason": "report_not_object"}
    integrity = report.get("integrity") if isinstance(report.get("integrity"), dict) else {}
    integrity_status = integrity.get("status")
    if integrity_status == "failed":
        return {**base, "status": "incomplete_integrity", "reason": "integrity_failed"}
    bindings_ok = (
        report.get("dataset_content_sha256") == expected.get("dataset_content_sha256")
        and report.get("config_sha256") == expected.get("config_sha256")
        and report.get("run_id") == expected.get("run_id")
    )
    if exit_code != 0 or integrity_status not in {"passed", "legacy_diagnostic"} or not bindings_ok:
        reason = "report_binding_mismatch" if not bindings_ok else "evaluator_nonzero"
        return {**base, "status": "evaluation_failed", "reason": reason}
    return {
        "status": "prepared_pending_independent_review",
        "score_published": report.get("formal_primary_published") is True,
        "smoke_complete": True,
        "reason": "evaluation_accepted",
        "metrics_status": report.get("metrics_status"),
        "primary_value": report.get("primary_value"),
    }


def recover_generation_evidence(events_path: Path) -> dict[str, Any]:
    """Read assistant text from the event file. Unobserved token counts stay null."""
    texts: list[str] = []
    tool_events: list[dict[str, Any]] = []
    starts = 0
    ends = 0
    complete: list[int] = []
    path = Path(events_path)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            stage = event.get("stage")
            if stage == "model_generate_start":
                starts += 1
            elif stage == "model_generate_end":
                ends += 1
                new_tokens = event.get("new_tokens")
                if isinstance(new_tokens, int) and not isinstance(new_tokens, bool):
                    complete.append(new_tokens)
                if isinstance(event.get("raw_assistant_text"), str):
                    texts.append(event["raw_assistant_text"])
            elif stage in {"tool_execute_start", "tool_execute_end"}:
                tool_events.append({
                    "stage": stage,
                    "name": event.get("name"),
                    "arguments": event.get("arguments"),
                    "response_text": event.get("response_text"),
                })
    observed = starts > 0 and starts == ends == len(complete)
    return {
        "raw_assistant_texts": texts,
        "tool_events": tool_events,
        "tokens": sum(complete) if observed else None,
        "generate_starts": starts,
        "generate_ends": ends,
    }


def generation_end_record(tokenizer: Any, output_row: Any, prompt_len: int) -> dict[str, Any]:
    """Decode the assistant text at the moment generation returns."""
    ids = output_row.tolist() if hasattr(output_row, "tolist") else list(output_row)
    text = tokenizer.decode(ids, skip_special_tokens=False)
    return {
        "stage": "model_generate_end",
        "prompt_tokens": prompt_len,
        "new_tokens": len(ids),
        "raw_assistant_text": text,
    }


def index_saved_responses(run_dir: Path) -> dict[str, Any]:
    """Re-check saved predictor files. This does not send a request or rewrite the run."""
    run_dir = Path(run_dir)
    requests = []
    for line in (run_dir / "predictor_requests.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            requests.append(json.loads(line))
    tasks = {}
    rows, input_errors = read_jsonl_strict(run_dir / "model_inputs.jsonl")
    for row in rows:
        smiles = row.get("task", {}).get("candidate_smiles")
        if isinstance(smiles, str):
            tasks[smiles] = row["task"]
    endpoint = load_json(run_dir / "predictor_endpoint.json")
    canonical = _predictor()._canonical
    indexed = []
    for request in requests:
        path = Path(request["response_path"])
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        item = {
            "candidate_smiles": request.get("candidate_smiles"),
            "attempt": request.get("attempt"),
            "http_status": request.get("http_status"),
            "response_sha256": digest,
            "recorded_response_sha256": request.get("response_sha256"),
            "sha_matches_record": digest == request.get("response_sha256"),
            "source_path": str(path),
            "params": request.get("params"),
            "started_at": request.get("started_at"),
            "ended_at": request.get("ended_at"),
        }
        if request.get("http_status") != 200:
            item["reusable"] = False
            item["body_kind"] = "non_json"
            indexed.append(item)
            continue
        try:
            payload = loads_strict(raw.decode("utf-8"))
        except Exception as exc:
            item["reusable"] = False
            item["parse_error"] = f"{type(exc).__name__}: {exc}"
            indexed.append(item)
            continue
        bound, identity_error = response_identity(payload, request["candidate_smiles"], canonical)
        peaks = peaks_from_payload(bound) if isinstance(bound, Mapping) and identity_error is None else None
        task = tasks.get(request["candidate_smiles"])
        peak_status = classify_prediction(peaks, task) if task is not None else "missing_task"
        params = request.get("params") or {}
        conditions_ok = (
            isinstance(payload, dict)
            and payload.get("solvent") == "CDCl3"
            and payload.get("mhz_h") == 400.0
            and params.get("solvent") == "CDCl3"
            and params.get("mhz_h") == 400.0
        )
        item.update({
            "identity_error": identity_error,
            "peak_status": peak_status,
            "conditions_ok": conditions_ok,
            "client_sha256": endpoint.get("client_sha256"),
            "client_sha_matches_approved": endpoint.get("client_sha256") == EXPECTED_CLIENT_SHA,
            "reusable": bool(
                identity_error is None
                and peak_status == "success"
                and conditions_ok
                and digest == request.get("response_sha256")
                and endpoint.get("client_sha256") == EXPECTED_CLIENT_SHA
            ),
        })
        indexed.append(item)
    by_candidate: dict[str, list[dict[str, Any]]] = {}
    for item in indexed:
        by_candidate.setdefault(item["candidate_smiles"], []).append(item)
    reusable = sorted(smiles for smiles, items in by_candidate.items() if any(item.get("reusable") for item in items))
    unresolved = sorted(smiles for smiles, items in by_candidate.items() if not any(item.get("reusable") for item in items))
    return {
        "run_dir": str(run_dir),
        "requests": len(requests),
        "model_input_errors": input_errors,
        "responses": indexed,
        "reusable_candidates": reusable,
        "unresolved_candidates": unresolved,
        "frozen_complete_cache": False,
        "requests_sent": 0,
    }


def run(config_path: Path, out: Path) -> int:
    out = Path(out)
    if (out / "run_started.json").exists():
        print("refusing to execute a directory that already started")
        return 2
    dirty = _registered_clean()
    if dirty:
        print("refusing to launch because registered files differ from HEAD")
        return 2
    if not (out / "dataset_manifest.json").is_file():
        print("refusing to launch before prepare")
        return 2
    config = load_approved_config(config_path)
    clock = RunClock(float(config["budgets"]["whole_run_seconds"]))
    dump_json(out / "run_started.json", {"started_at": _now(), "monotonic_start": clock.start})
    dump_json(out / "run_clock.json", {
        "whole_run_seconds": clock.seconds,
        "started_at": _now(),
        "deadline_at_epoch": time.time() + clock.seconds,
        "clock": "monotonic",
        "reset_on_retry": False,
    })
    status: dict[str, Any] = {
        "status": "running",
        "real_inference_ready": False,
        "run_executed": False,
        "smoke_complete": False,
        "score_published": False,
        "cache_prepared": False,
        "model_loaded": False,
    }
    dump_json(out / "status.json", status)
    poll = _start_gpu_poll(out)
    code = 2
    try:
        code = _run_body(config, out, clock, status, config_path)
    except Exception as exc:
        status["status"] = "runtime_failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["score_published"] = False
        status["smoke_complete"] = False
        dump_json(out / "status.json", status)
        print(status["error"])
        code = 2
    finally:
        _stop_gpu_poll(poll)
        dump_json(out / "gpu_memory_peaks.json", {
            "device_observed_peak_mib": poll["peaks"],
            "source": "nvidia-smi memory.used",
            "kernel_active_time": False,
        })
        try:
            recorded = load_json(out / "run_clock.json") if (out / "run_clock.json").is_file() else {}
            recorded["monotonic_start"] = clock.start
            recorded["monotonic_end"] = time.monotonic()
            recorded["elapsed_seconds"] = recorded["monotonic_end"] - clock.start
            recorded["budget_extended"] = False
            dump_json(out / "run_clock.json", recorded)
        except Exception as exc:
            print(f"run clock update failed: {type(exc).__name__}: {exc}")
        try:
            summarize(out)
        except Exception as exc:
            print(f"summarize failed: {type(exc).__name__}: {exc}")
    return code


def _run_body(config: Mapping[str, Any], out: Path, clock: RunClock, status: dict[str, Any], config_path: Path) -> int:
    binding = verify_run_binding(config, config_path, out)
    dump_json(out / "binding_report.json", binding)
    if not binding["ok"]:
        status["status"] = "incomplete_integrity"
        status["reason"] = "binding_mismatch"
        status["score_published"] = False
        status["smoke_complete"] = False
        status["real_inference_ready"] = False
        status["run_executed"] = False
        dump_json(out / "status.json", status)
        return 2
    rows, errors = _read_inputs(out / "model_inputs.jsonl")
    if errors:
        status["status"] = "incomplete_integrity"
        dump_json(out / "status.json", status)
        return 2
    selection = load_json(out / "selection.json")
    by_rank = {row["record_id"]: row for row in selection["records"]}
    ordered = []
    for row in rows:
        meta = by_rank[row["record_id"]]
        ordered.append({**row, "selection_rank": meta["selection_rank"], "worker_slot": meta["worker_slot"]})
    ordered.sort(key=lambda row: row["selection_rank"])
    assets = _asset_preflight(clock, out)
    gpus = _gpu_inventory()
    dump_json(out / "gpu_inventory.json", {"host": socket.gethostname(), "gpus": gpus, "terminate_unrelated_processes": False})
    if len(gpus) != 8 or not assets["ok"]:
        status["status"] = "runtime_failed"
        status["reason"] = "asset_or_gpu_mismatch" if assets["ok"] else "asset_mismatch"
        status["score_published"] = False
        status["smoke_complete"] = False
        dump_json(out / "status.json", status)
        return 2
    predictor = describe_predictor()
    dump_json(out / "predictor_endpoint.json", predictor)
    if not predictor["client_sha_matches_approved"]:
        status["status"] = "runtime_failed"
        status["reason"] = "predictor_client_hash_mismatch"
        dump_json(out / "status.json", status)
        return 2
    legacy_cache = loads_strict(PREDICTION_CACHE.read_text(encoding="utf-8"))
    _canonical = _predictor()._canonical

    transport = legacy_transport if predictor["endpoint"]["legacy"] else http_transport
    filled = fill_selected_cache(
        ordered,
        legacy_cache,
        transport,
        clock=clock,
        canonical=_canonical,
        out_dir=out,
        max_attempts_per_candidate=int(config["predictor"]["max_attempts_per_unique_candidate"]),
        max_attempts_total=int(config["predictor"]["max_prediction_attempts_total"]),
        concurrency=int(config["predictor"]["request_concurrency"]),
        request_timeout_s=float(config["predictor"]["request_timeout_seconds"]),
    )
    if not filled["ready"] or clock.expired():
        status["status"] = "incomplete_deadline" if clock.expired() and not filled["ready"] else "cache_not_ready"
        status["cache_prepared"] = False
        legacy_sha = file_sha256(PREDICTION_CACHE)
        dump_json(out / "cache_failures.json", filled["failures"])
        dump_json(out / "cache_manifest.json", {
            "frozen": False,
            "ready": False,
            "legacy_hits": filled["legacy_hits"],
            "network_requests_during_preparation": filled["network_requests"],
            "backend_version": filled["backend_version"],
            "unique_candidate_strings": filled["unique_candidate_strings"],
            "unique_canonical_strings": filled["unique_canonical_strings"],
            "legacy_cache_sha256": legacy_sha,
            "legacy_cache_unchanged": legacy_sha == LEGACY_CACHE_SHA,
            "inference_allow_remote_predict": False,
        })
        dump_json(out / "status.json", status)
        return 2
    manifest = _write_frozen_cache(out, filled["cache"], {
        "legacy_hits": filled["legacy_hits"],
        "network_requests_during_preparation": filled["network_requests"],
        "backend_version": filled["backend_version"],
        "unique_candidate_strings": filled["unique_candidate_strings"],
        "unique_canonical_strings": filled["unique_canonical_strings"],
        "endpoint": predictor["endpoint"],
        "client_sha256": predictor["client_sha256"],
        "inference_allow_remote_predict": False,
    })
    coverage = cache_coverage(ordered, loads_strict((out / "smoke_prediction_cache.json").read_text(encoding="utf-8")), _canonical)
    if not coverage["ready"] or file_sha256(out / "smoke_prediction_cache.json") != manifest["sha256"]:
        status["status"] = "cache_not_ready"
        dump_json(out / "status.json", status)
        return 2
    status["cache_prepared"] = True
    status["real_inference_ready"] = True
    dump_json(out / "status.json", status)
    return _run_workers(config, out, clock, status, ordered, gpus, manifest)


def _worker_command(slot_dir: Path, gpu: Mapping[str, str]) -> tuple[list[str], dict[str, str]]:
    command = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "worker",
        "--slot-dir",
        str(slot_dir),
        "--expected-uuid",
        gpu["uuid"],
        "--visible-index",
        gpu["index"],
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu["index"]
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return command, env


def _spawn_real_worker(slot_dir: Path, gpu: Mapping[str, str]) -> subprocess.Popen:
    command, env = _worker_command(slot_dir, gpu)
    log_name = "worker_restart.log" if (slot_dir / "worker.log").exists() else "worker.log"
    return run_owned_worker(command, env, slot_dir / log_name)


def _run_workers(
    config,
    out: Path,
    clock: RunClock,
    status: dict[str, Any],
    ordered,
    gpus,
    cache_manifest,
    spawn_worker: Callable[..., subprocess.Popen] | None = None,
) -> int:
    lifecycle: dict[str, Any] = {
        "monotonic_start": time.monotonic(),
        "deadline_reason": None,
        "created_pids": [],
        "cleanup_overrun_seconds": None,
        "budget_extended": False,
        "compute_budget_seconds": clock.seconds,
    }
    out.mkdir(parents=True, exist_ok=True)
    workers: dict[int, dict[str, Any]] = {}
    spawn = spawn_worker or _spawn_real_worker
    code = 2
    try:
        code = _schedule_workers(config, out, clock, status, ordered, gpus, cache_manifest, workers, lifecycle, spawn)
    except Exception as exc:
        lifecycle["deadline_reason"] = lifecycle.get("deadline_reason") or "exception"
        status["status"] = "runtime_failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["score_published"] = False
        status["smoke_complete"] = False
        status["real_inference_ready"] = False
        dump_json(out / "status.json", status)
        code = 2
    finally:
        extra = _stop_workers(workers, out)
        previous = float(lifecycle.get("cleanup_overrun_seconds") or 0.0)
        lifecycle["cleanup_overrun_seconds"] = previous + extra
        lifecycle["monotonic_end"] = time.monotonic()
        lifecycle["elapsed_seconds"] = lifecycle["monotonic_end"] - lifecycle["monotonic_start"]
        lifecycle["created_pids"] = [
            {"slot": slot, "pid": workers[slot]["process"].pid}
            for slot in sorted(workers)
            if workers[slot].get("process") is not None
        ]
        lifecycle["unscheduled_not_fabricated"] = True
        dump_json(out / "worker_lifecycle.json", lifecycle)
    return code


def _schedule_workers(
    config,
    out: Path,
    clock: RunClock,
    status: dict[str, Any],
    ordered,
    gpus,
    cache_manifest,
    workers: dict[int, dict[str, Any]],
    lifecycle: dict[str, Any],
    spawn_worker: Callable[..., subprocess.Popen],
) -> int:
    inventory = {row["index"]: row for row in gpus}

    def _stop_before_inference(reason: str) -> int:
        lifecycle["deadline_reason"] = reason
        retained = retain_started(ordered, set())
        dump_json(out / "unscheduled.json", retained)
        ready_rows = []
        for slot in sorted(workers):
            ready = workers[slot].get("ready")
            if isinstance(ready, dict):
                ready_rows.append(ready)
        dump_json(out / "worker_ready.json", {"workers": ready_rows, "slots_created": sorted(workers)})
        deadline = reason in {"before_load", "during_load", "after_partial_ready"} or clock.expired()
        status["status"] = "incomplete_deadline" if deadline else "runtime_failed"
        status["reason"] = reason
        status["run_executed"] = False
        status["model_loaded"] = False
        status["score_published"] = False
        status["smoke_complete"] = False
        status["real_inference_ready"] = False
        dump_json(out / "status.json", status)
        return 2

    load_slots = list(range(8))
    started_load = 0
    while started_load < 8 and not clock.expired():
        batch = load_slots[started_load:started_load + int(config["gpu"]["model_load_concurrency"])]
        spawned = []
        for slot in batch:
            if clock.expired():
                break
            slot_dir = out / "workers" / f"slot_{slot}"
            slot_dir.mkdir(parents=True, exist_ok=True)
            process = spawn_worker(slot_dir, inventory[str(slot)])
            workers[slot] = {"process": process, "slot_dir": slot_dir, "ready": None}
            spawned.append(slot)
        if not spawned:
            break
        for slot in spawned:
            ready = _wait_ready(workers[slot]["slot_dir"], workers[slot]["process"], clock)
            workers[slot]["ready"] = ready
            if ready is None:
                return _stop_before_inference("during_load" if clock.expired() else "model_load_failed")
        started_load += len(spawned)
        if len(spawned) < len(batch):
            break
    if len(workers) < 8 or any(workers[slot].get("ready") is None for slot in workers) or clock.expired():
        if not workers:
            reason = "before_load"
        elif all(workers[slot].get("ready") is not None for slot in workers):
            reason = "after_partial_ready"
        elif clock.expired():
            reason = "during_load"
        else:
            reason = "model_load_failed"
        return _stop_before_inference(reason)
    ready_files = [workers[slot]["ready"] for slot in range(8)]
    dump_json(out / "worker_ready.json", {"workers": ready_files, "slots_created": list(range(8))})
    if not model_loaded_from_evidence(ready_files):
        status["status"] = "runtime_failed"
        status["reason"] = "model_evidence_incomplete"
        status["run_executed"] = False
        status["model_loaded"] = False
        status["score_published"] = False
        status["smoke_complete"] = False
        dump_json(out / "status.json", status)
        return 2
    status["model_loaded"] = True
    status["run_executed"] = True
    dump_json(out / "status.json", status)
    run_id = "step03b-" + datetime.now(SHANGHAI).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    dump_json(out / "run_id.json", {"run_id": run_id})
    terminals = []
    started_ids: set[str] = set()
    integrity = False
    unclassified = False
    by_slot: dict[int, list[dict[str, Any]]] = {slot: [] for slot in range(8)}
    for row in ordered:
        by_slot[row["worker_slot"]].append(row)
    next_index = {slot: 0 for slot in range(8)}
    inflight: dict[int, dict[str, Any]] = {}
    reloading: set[int] = set()

    def _note(result: Mapping[str, Any], row: Mapping[str, Any]) -> None:
        nonlocal integrity, unclassified
        if result.get("integrity"):
            integrity = True
        if result.get("unclassified") or (result.get("classified") is False and result.get("fail_reason") != "timeout"):
            unclassified = True
        destination = out / "items" / row["record_id"]
        destination.mkdir(parents=True, exist_ok=True)
        dump_json(destination / "result.json", result)
        if not result.get("integrity") and not result.get("unclassified"):
            prediction = _prediction_from_terminal(result, run_id)
            if prediction is not None:
                terminals.append(prediction)

    def _missing_result(job: Mapping[str, Any], reason: str) -> dict[str, Any]:
        rank = job["row"]["selection_rank"]
        events_path = job["result_path"].with_name(f"events_{rank}.jsonl")
        evidence = recover_generation_evidence(events_path)
        return {
            "pair_id": job["row"]["pair_id"],
            "record_id": job["row"]["record_id"],
            "run_id": run_id,
            "fail_reason": "timeout" if reason in {"timeout", "job_deadline"} else None,
            "classified": reason in {"timeout", "job_deadline"},
            "unclassified": reason not in {"timeout", "job_deadline"},
            "integrity": False,
            "raw_final_text": None,
            "raw_assistant_texts": evidence["raw_assistant_texts"],
            "tool_events": evidence["tool_events"],
            "observed_task_sha256": None,
            "tokens": None if evidence["generate_starts"] != evidence["generate_ends"] else evidence["tokens"],
            "generate_starts": evidence["generate_starts"],
            "generate_ends": evidence["generate_ends"],
            "events_path": str(events_path),
            "elapsed_seconds": time.monotonic() - job["started"],
            "watchdog": {"terminated": True, "reason": reason},
        }

    def _begin_restart(slot: int) -> None:
        if clock.expired() or slot in reloading:
            return
        slot_dir = workers[slot]["slot_dir"]
        ready_path = slot_dir / "ready.json"
        if ready_path.exists():
            ready_path.unlink()
        workers[slot]["process"] = spawn_worker(slot_dir, inventory[str(slot)])
        workers[slot]["restart_failed"] = False
        reloading.add(slot)

    def _poll_reloads() -> None:
        for slot in list(reloading):
            ready_path = workers[slot]["slot_dir"] / "ready.json"
            process = workers[slot]["process"]
            if ready_path.is_file():
                workers[slot]["ready"] = load_json(ready_path)
                reloading.discard(slot)
            elif process.poll() is not None or clock.expired():
                workers[slot]["restart_failed"] = True
                reloading.discard(slot)

    def _launch(slot: int) -> bool:
        if slot in inflight or slot in reloading or workers[slot].get("restart_failed"):
            return False
        if next_index[slot] >= len(by_slot[slot]) or clock.expired():
            return False
        if workers[slot]["process"].poll() is not None:
            _begin_restart(slot)
            return False
        worker = workers[slot]
        row = by_slot[slot][next_index[slot]]
        item_budget = min(float(config["budgets"]["per_item_seconds"]), max(0.0, clock.remaining()))
        if item_budget <= 0:
            return False
        rank = row["selection_rank"]
        result_path = worker["slot_dir"] / f"result_{rank}.json"
        _dump_atomic(worker["slot_dir"] / f"assign_{rank}.json", job_envelope(row, run_id))
        started_ids.add(row["record_id"])
        inflight[slot] = {
            "row": row,
            "result_path": result_path,
            "started": time.monotonic(),
            "deadline": time.monotonic() + item_budget,
        }
        next_index[slot] += 1
        return True

    def _kill_slot(slot: int) -> None:
        process = workers[slot]["process"]
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    for slot in range(8):
        _launch(slot)
    while True:
        if clock.expired():
            lifecycle["deadline_reason"] = lifecycle.get("deadline_reason") or "during_inference"
            for slot, job in list(inflight.items()):
                _kill_slot(slot)
                if not job["result_path"].is_file():
                    _dump_atomic(job["result_path"], _missing_result(job, "job_deadline"))
                _note(load_json(job["result_path"]), job["row"])
            inflight.clear()
            break
        _poll_reloads()
        finished: list[tuple[int, str]] = []
        for slot, job in inflight.items():
            process = workers[slot]["process"]
            if job["result_path"].is_file():
                finished.append((slot, "result"))
            elif process.poll() is not None:
                finished.append((slot, "crashed"))
            elif time.monotonic() >= job["deadline"]:
                _kill_slot(slot)
                finished.append((slot, "timeout"))
        for slot, reason in finished:
            job = inflight.pop(slot)
            if not job["result_path"].is_file():
                _dump_atomic(job["result_path"], _missing_result(job, reason))
            _note(load_json(job["result_path"]), job["row"])
        launched = False
        for slot in range(8):
            launched = _launch(slot) or launched
        pending = bool(inflight or reloading) or any(
            next_index[slot] < len(by_slot[slot]) and not workers[slot].get("restart_failed")
            for slot in range(8)
        )
        if not pending:
            break
        if not finished and not launched:
            time.sleep(0.05)
    if lifecycle.get("deadline_reason") is None and clock.expired():
        lifecycle["deadline_reason"] = "during_inference"
    retained = retain_started(ordered, started_ids)
    decision = publication_decision(
        expected=len(ordered),
        terminals=terminals,
        unscheduled=retained["unscheduled"],
        integrity=integrity,
        unclassified=unclassified,
        load_failed=False,
        cache_ready=True,
        asset_ok=True,
    )
    dump_json(out / "unscheduled.json", retained)
    status["run_id"] = run_id
    status["real_inference_ready"] = True
    status["run_executed"] = True
    status["cache_sha256"] = cache_manifest["sha256"]
    if not decision.get("eligible_for_evaluation"):
        dump_json(out / "partial_terminals.json", {"terminals": terminals, "decision": decision})
        status["status"] = decision["status"]
        status["score_published"] = False
        status["smoke_complete"] = False
        status["unscheduled"] = decision["unscheduled"]
        status["terminal_count"] = decision["terminal_count"]
        dump_json(out / "status.json", status)
        return 2
    merged = merge_prediction_rows(terminals)
    dump_json(out / "predictions.json", {
        "schema_version": PREDICTION_SCHEMA,
        "profile": "standalone",
        "run_id": run_id,
        "official_c0_run": False,
        "predictions": merged,
    })
    detail = {
        "profile": A0_PROFILE,
        "weights": str(A0_ROOT),
        "cache_sha256": cache_manifest["sha256"],
        "dataset_content_sha256": load_json(out / "effective_config.json")["dataset_content_sha256"],
        "generation": config["model"]["generation"],
        "tool_names": list(TOOL_NAMES),
    }
    version = "a0smoke." + sha256_text(canonical_json(detail))[:20]
    if EVALUATED_VERSION_RE.fullmatch(version) is None:
        raise RuntimeError("evaluated_version does not match the evaluator pattern")
    prepared = load_json(out / "dataset_manifest.json")
    gold = load_json(out / "gold_sidecar.json")
    parsed_config = load_config(load_json(out / "config.json"))
    dump_json(out / "evaluated_version_detail.json", detail)
    dump_json(out / "run_manifest.json", {
        "schema_version": RUN_SCHEMA,
        "run_id": run_id,
        "dataset_id": prepared["dataset_id"],
        "dataset_content_sha256": prepared["content_sha256"],
        "gold_sidecar_sha256": gold["content_sha256"],
        "evaluated_version": version,
        "evaluated_version_detail_sha256": sha256_text(canonical_json(detail)),
        "evaluator_version": EVALUATOR_VERSION,
        "config_sha256": parsed_config["content_sha256"],
        "pair_to_record": {str(row["pair_id"]): row["record_id"] for row in ordered},
        "official_baseline_run": False,
        "not_an_official_c0_run": True,
        "purpose": "step_03b_real_smoke",
        "c0_executed": False,
        "model_loaded": True,
        "synthetic": False,
        "backend": "real",
        "inference_remote_requests": 0,
    })
    exit_code = evaluate_directory(out)
    accepted = _accept_evaluation(out, exit_code=exit_code, expected={
        "dataset_content_sha256": prepared["content_sha256"],
        "config_sha256": parsed_config["content_sha256"],
        "run_id": run_id,
    })
    status["status"] = accepted["status"]
    status["score_published"] = accepted["score_published"]
    status["smoke_complete"] = accepted["smoke_complete"]
    status["evaluation_reason"] = accepted.get("reason")
    status["metrics_status"] = accepted.get("metrics_status")
    status["primary_value"] = accepted.get("primary_value")
    status["evaluator_exit_code"] = exit_code
    dump_json(out / "status.json", status)
    return 0 if accepted["smoke_complete"] else 2


def _restart_worker(slot: int, gpu: Mapping[str, str], clock: RunClock, workers: dict[int, dict[str, Any]]) -> bool:
    if clock.expired():
        return False
    slot_dir = workers[slot]["slot_dir"]
    ready_path = slot_dir / "ready.json"
    if ready_path.exists():
        ready_path.unlink()
    command, env = _worker_command(slot_dir, gpu)
    process = run_owned_worker(command, env, slot_dir / "worker_restart.log")
    workers[slot]["process"] = process
    ready = _wait_ready(slot_dir, process, clock)
    workers[slot]["ready"] = ready
    return ready is not None


def _stop_workers(workers: Mapping[int, Mapping[str, Any]], out: Path | None = None) -> float:
    started = time.monotonic()
    for worker in workers.values():
        process = worker.get("process")
        if process is None or process.poll() is not None:
            continue
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
    deadline = time.monotonic() + 20
    for worker in workers.values():
        process = worker.get("process")
        if process is None or process.poll() is not None:
            continue
        remaining = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
    overrun = time.monotonic() - started
    if out is not None:
        dump_json(out / "shutdown.json", {
            "overrun_seconds": overrun,
            "budget_extended": False,
            "recorded_at": _now(),
        })
    return overrun


def _mib(text: str) -> int | None:
    token = str(text).split()[0] if str(text).split() else ""
    try:
        return int(float(token))
    except ValueError:
        return None


def _start_gpu_poll(out: Path) -> dict[str, Any]:
    stop = threading.Event()
    peaks: dict[str, int] = {}

    def loop() -> None:
        while not stop.is_set():
            rows = []
            for row in _gpu_inventory():
                used = _mib(row.get("memory_used", ""))
                if used is not None:
                    peaks[row["index"]] = max(peaks.get(row["index"], 0), used)
                rows.append({**row, "memory_used_mib": used})
            _append_jsonl(out / "gpu_memory.jsonl", {"time": _now(), "gpus": rows})
            stop.wait(10)

    thread = threading.Thread(target=loop, name="step03b-gpu-poll", daemon=True)
    thread.start()
    return {"stop": stop, "thread": thread, "peaks": peaks}


def _stop_gpu_poll(poll: Mapping[str, Any] | None) -> None:
    if not poll:
        return
    poll["stop"].set()
    poll["thread"].join(timeout=15)


def summarize(out: Path) -> dict[str, Any]:
    out = Path(out)
    status = load_json(out / "status.json") if (out / "status.json").is_file() else {"status": "missing"}
    report = load_json(out / "evaluation_report.json") if (out / "evaluation_report.json").is_file() else None
    tools_seen = set()
    for path in (out / "items").glob("*/events_*.jsonl") if (out / "items").is_dir() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("stage") == "tool_execute_start" and event.get("name"):
                tools_seen.add(event["name"])
    for slot in (out / "workers").glob("slot_*/events_*.jsonl") if (out / "workers").is_dir() else []:
        for line in slot.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("stage") == "tool_execute_start" and event.get("name"):
                tools_seen.add(event["name"])
    summary = {
        "status": status.get("status"),
        "real_inference_ready": status.get("real_inference_ready"),
        "run_executed": status.get("run_executed"),
        "smoke_complete": status.get("smoke_complete"),
        "score_published": status.get("score_published"),
        "official_c0": False,
        "full_search_dev": False,
        "gate_dev": False,
        "test_2000": False,
        "training": False,
        "improvement_candidate": False,
        "historical_85_4_claimed": False,
        "tools_observed": sorted(tools_seen),
        "tools_not_observed": [name for name in TOOL_NAMES if name not in tools_seen],
        "primary": None if report is None else report.get("primary_value"),
        "metrics": None if report is None else report.get("metrics"),
        "formal_primary_published": None if report is None else report.get("formal_primary_published"),
        "integrity": None if report is None else report.get("integrity"),
        "cost_report": _cost_report(out, sorted(tools_seen)),
    }
    dump_json(out / "smoke_summary.json", summary)
    return summary


def _cost_report(out: Path, tools_seen: Sequence[str]) -> dict[str, Any]:
    requests = []
    request_path = out / "predictor_requests.jsonl"
    if request_path.is_file():
        for line in request_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                requests.append(json.loads(line))
    items = []
    if (out / "items").is_dir():
        for result_path in sorted((out / "items").glob("*/result.json")):
            row = load_json(result_path)
            items.append({
                "record_id": row.get("record_id"),
                "pair_id": row.get("pair_id"),
                "elapsed_seconds": row.get("elapsed_seconds"),
                "tokens": row.get("tokens"),
                "fail_reason": row.get("fail_reason"),
                "tool_execute_attempts": row.get("tool_execute_attempts"),
                "network_requests": row.get("network_requests"),
                "integrity": row.get("integrity"),
                "unclassified": row.get("unclassified"),
            })
    cache = load_json(out / "cache_manifest.json") if (out / "cache_manifest.json").is_file() else {}
    shutdown = load_json(out / "shutdown.json") if (out / "shutdown.json").is_file() else {}
    peaks = load_json(out / "gpu_memory_peaks.json") if (out / "gpu_memory_peaks.json").is_file() else {}
    torch_peaks = []
    if (out / "worker_ready.json").is_file():
        for worker in load_json(out / "worker_ready.json").get("workers") or []:
            if isinstance(worker, dict):
                torch_peaks.append({
                    "device_uuid": worker.get("device_uuid"),
                    "max_memory_allocated": worker.get("max_memory_allocated"),
                    "visible_index": worker.get("visible_index"),
                })
    known = [row.get("tokens") for row in items]
    report = {
        "cache_preparation": {
            "network_requests": sum(1 for row in requests if row.get("network")),
            "legacy_hits": sum(1 for row in requests if row.get("source") == "legacy_cache"),
            "backend_version": cache.get("backend_version", "unknown"),
            "unique_candidate_strings": cache.get("unique_candidate_strings"),
            "unique_canonical_strings": cache.get("unique_canonical_strings"),
            "frozen": cache.get("frozen", False),
        },
        "inference_network_requests": sum(int(row.get("network_requests") or 0) for row in items),
        "items": items,
        "known_generated_tokens": None if not items or any(value is None for value in known) else sum(known),
        "known_generated_tokens_completed_sum": sum(value for value in known if isinstance(value, int)),
        "device_observed_peak_mib": peaks.get("device_observed_peak_mib", {}),
        "torch_allocated_at_ready": torch_peaks,
        "shutdown_overrun_seconds": shutdown.get("overrun_seconds"),
        "budget_extended": False,
        "tool_cache_hits": None,
        "coverage": {
            "tools_observed": list(tools_seen),
            "tools_not_observed": [name for name in TOOL_NAMES if name not in set(tools_seen)],
            "item_results": len(items),
        },
        "note": "tool_cache_hits stay null unless a runtime flag reports them. Device peak is nvidia-smi memory.used. A generate start without an end leaves that item's tokens null.",
    }
    dump_json(out / "cost_report.json", report)
    return report


def worker_main(slot_dir: Path, expected_uuid: str, visible_index: str) -> int:
    """Load one A0 replica on the single visible GPU and consume assign files."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != visible_index:
        dump_json(slot_dir / "load_error.json", {"error": "CUDA_VISIBLE_DEVICES was not restricted before import"})
        return 2
    import torch
    from step_03a_baseline import _import_agent

    agent = _import_agent()
    if torch.cuda.device_count() != 1:
        dump_json(slot_dir / "load_error.json", {"error": "worker sees more than cuda:0", "count": torch.cuda.device_count()})
        return 2
    props = torch.cuda.get_device_properties(0)
    actual_uuid = str(getattr(props, "uuid", ""))
    if expected_uuid.lower() not in actual_uuid.lower() and actual_uuid.lower() not in expected_uuid.lower():
        dump_json(slot_dir / "load_error.json", {"error": "uuid mismatch", "expected": expected_uuid, "actual": actual_uuid})
        return 2
    tok, model = agent.load_model_and_tokenizer(str(A0_ROOT))
    generation = {
        "max_new_tokens": 1024,
        "do_sample": False,
        "repetition_penalty": 1.05,
        "use_cache": True,
        "pad_token_id": tok.eos_token_id,
        "eos_token_id": getattr(tok, "eos_token_id", None),
        "dtype": "bfloat16",
        "device_map": "cuda",
        "stop_markers": ["</tool_call>", "</answer>", "<|im_end|>"],
        "generation_config": _plain_json(getattr(model, "generation_config", None)),
        "ignored_when_do_sample_false": ["temperature", "top_p", "top_k"],
    }
    _dump_atomic(slot_dir / "ready.json", {
        "model_loaded": True,
        "backend": "real",
        "weights_path": str(A0_ROOT),
        "device_uuid": expected_uuid,
        "torch_uuid": actual_uuid,
        "visible_index": visible_index,
        "cuda_device": "cuda:0",
        "generation_parameters": generation,
        "max_memory_allocated": int(torch.cuda.max_memory_allocated()),
    })
    cache_path = slot_dir.parents[1] / "smoke_prediction_cache.json"
    seen: set[str] = set()
    while not (slot_dir / "stop").exists():
        assigns = sorted(slot_dir.glob("assign_*.json"))
        fresh = [path for path in assigns if path.name not in seen and not (slot_dir / f"result_{path.stem.split('_', 1)[1]}.json").is_file()]
        if not fresh:
            if len(list(slot_dir.glob("result_*.json"))) >= 2:
                break
            time.sleep(0.2)
            continue
        for assign in fresh:
            seen.add(assign.name)
            _worker_item(agent, tok, model, cache_path, assign, slot_dir)
    return 0


def _worker_item(agent, tok, model, cache_path: Path, assign: Path, slot_dir: Path) -> None:
    import asyncio

    envelope = load_json(assign)
    rank = assign.stem.split("_", 1)[1]
    events = slot_dir / f"events_{rank}.jsonl"
    network_calls = {"count": 0}

    def log(event: dict[str, Any]) -> None:
        event["record_id"] = envelope["record_id"]
        event["pair_id"] = envelope["pair_id"]
        event["time"] = _now()
        _append_jsonl(events, event)

    leaked = [key for key in envelope if key in FORBIDDEN_JOB_KEYS]
    leaked.extend(key for key in envelope.get("task", {}) if key in FORBIDDEN_JOB_KEYS)
    if leaked:
        _dump_atomic(slot_dir / f"result_{rank}.json", {
            "pair_id": envelope.get("pair_id"),
            "record_id": envelope.get("record_id"),
            "run_id": envelope.get("run_id"),
            "integrity": True,
            "classified": False,
            "fail_reason": None,
            "exception_type": "ForbiddenJobField",
            "detail": leaked,
        })
        return

    predictor = _predictor()
    original_predict = predictor.predict_nmr_peaks

    def _blocked(*_args, **_kwargs):
        network_calls["count"] += 1
        log({"stage": "remote_predict_blocked"})
        raise RuntimeError("remote prediction during cache_only inference")

    predictor.predict_nmr_peaks = _blocked
    original_messages = agent.make_messages

    def _messages(case, system_prompt=None):
        messages = original_messages(case, system_prompt)
        user = next(item["content"] for item in messages if item["role"] == "user")
        system = next(item["content"] for item in messages if item["role"] == "system")
        log({"stage": "make_messages", "user_sha256": _sha_bytes(user), "system_sha256": _sha_bytes(system)})
        return messages

    agent.make_messages = _messages

    class _Model:
        def __init__(self, inner):
            self._inner = inner

        @property
        def device(self):
            return self._inner.device

        def generate(self, **kwargs):
            log({"stage": "model_generate_start"})
            output = self._inner.generate(**kwargs)
            try:
                prompt = int(kwargs["input_ids"].shape[1])
                log(generation_end_record(tok, output[0, prompt:], prompt))
            except Exception as exc:
                log({
                    "stage": "model_generate_end",
                    "new_tokens": None,
                    "raw_assistant_text": None,
                    "exception_type": type(exc).__name__,
                })
            return output

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _Tool:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def _name(self) -> str | None:
            return getattr(self, "name", None) or getattr(self._inner, "name", None)

        async def create(self, *args, **kwargs):
            log({"stage": "tool_create_start", "name": self._name()})
            try:
                result = await self._inner.create(*args, **kwargs)
            except Exception as exc:
                log({"stage": "tool_create_error", "name": self._name(), "exception_type": type(exc).__name__})
                raise
            log({"stage": "tool_create_end", "name": self._name()})
            return result

        async def execute(self, instance_id, arguments, **kwargs):
            log({"stage": "tool_execute_start", "name": self._name(), "arguments": arguments})
            try:
                response, reward, metrics = await self._inner.execute(instance_id, arguments, **kwargs)
            except Exception as exc:
                log({"stage": "tool_execute_error", "name": self._name(), "exception_type": type(exc).__name__})
                raise
            log({
                "stage": "tool_execute_end",
                "name": self._name(),
                "response_text": getattr(response, "text", None),
            })
            return response, reward, metrics

        async def release(self, *args, **kwargs):
            return await self._inner.release(*args, **kwargs)

    schemas = agent.a0_openai_schemas_by_name() if hasattr(agent, "a0_openai_schemas_by_name") else None
    if schemas is None:
        from recipe.nmr_matching_agent.prompt import a0_openai_schemas_by_name

        schemas = a0_openai_schemas_by_name()
    tools = {}
    for name, tool in agent.load_tools(
        prediction_cache_path=str(cache_path),
        allow_remote_predict=False,
        tool_names=list(TOOL_NAMES),
        schemas=schemas,
    ).items():
        wrapped = _Tool(tool)
        wrapped.name = name
        tools[name] = wrapped
    try:
        result = asyncio.run(agent.run_agent(
            tok,
            _Model(model),
            dict(envelope["task"]),
            profile=A0_PROFILE,
            tools=tools,
            max_turns=6,
            max_new_tokens=1024,
        ))
    except agent.ExecutionIntegrityError as exc:
        log({"stage": "integrity", "exception_type": type(exc.original).__name__})
        _dump_atomic(slot_dir / f"result_{rank}.json", {
            "pair_id": envelope["pair_id"],
            "record_id": envelope["record_id"],
            "run_id": envelope["run_id"],
            "integrity": True,
            "classified": False,
            "fail_reason": None,
            "exception_type": type(exc.original).__name__,
            "raw_final_text": exc.context.get("raw_final_text"),
            "observed_task_sha256": None,
            "attempts": exc.context.get("attempts"),
            "elapsed_seconds": exc.context.get("elapsed_seconds"),
            "network_requests": network_calls["count"],
        })
        return
    finally:
        predictor.predict_nmr_peaks = original_predict
        agent.make_messages = original_messages
    evidence = recover_generation_evidence(events)
    unclassified = result.get("classified") is False
    _dump_atomic(slot_dir / f"result_{rank}.json", {
        "pair_id": envelope["pair_id"],
        "record_id": envelope["record_id"],
        "run_id": envelope["run_id"],
        "unclassified": unclassified,
        "classified": result.get("classified"),
        "fail_reason": result.get("fail_reason"),
        "raw_final_text": result.get("raw_final_text"),
        "raw_assistant_texts": evidence["raw_assistant_texts"],
        "reconstructed_answer": result.get("reconstructed_answer"),
        "observed_task_sha256": result.get("observed_task_sha256"),
        "tool_execute_attempts": result.get("tool_execute_attempts"),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "attempts": result.get("attempts"),
        "transcript": result.get("transcript"),
        "tokens": evidence["tokens"],
        "network_requests": network_calls["count"],
        "integrity": network_calls["count"] > 0,
        "events_path": str(events),
    })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="step_03b_smoke", description=(
        "Step 03B smoke. prepare does not load a model or call a predictor. "
        "run is the authorized 16-row cache_only execution. summarize is read-only."
    ))
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--config", required=True)
    prepare_parser.add_argument("--out", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--out", required=True)
    summary_parser = sub.add_parser("summarize")
    summary_parser.add_argument("--out", required=True)
    worker_parser = sub.add_parser("worker")
    worker_parser.add_argument("--slot-dir", required=True)
    worker_parser.add_argument("--expected-uuid", required=True)
    worker_parser.add_argument("--visible-index", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        result = prepare(Path(args.config), Path(args.out))
        print(f"prepared records={result['records']} model_loaded={result['model_loaded']}")
        return 0
    if args.command == "run":
        return run(Path(args.config), Path(args.out))
    if args.command == "summarize":
        summary = summarize(Path(args.out))
        print(f"status={summary['status']} smoke_complete={summary['smoke_complete']}")
        return 0
    if args.command == "worker":
        return worker_main(Path(args.slot_dir), args.expected_uuid, args.visible_index)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
