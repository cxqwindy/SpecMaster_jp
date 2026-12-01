"""Read-only predictor coverage and the two unbound step 03B strategies.

Nothing in this module calls the NMR predictor or opens a network connection.
A client-file hash is not a remote model version.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from step_03a_profile import A0_CHECKPOINT, A0_ROOT, PREDICTION_CACHE, WEIGHT_FILES

Lookup = Callable[[str], str | None]

RECORDED_WEIGHTS = {
    "model-00001-of-00002.safetensors": {
        "bytes": 49921162112,
        "sha256": "d59b62768da144d7d714c54aeb914ddb7643cc3ce73113c027c8133ade845d7f",
    },
    "model-00002-of-00002.safetensors": {
        "bytes": 15603167272,
        "sha256": "cd0f8ab63cf6c9335adcc16dede7967a28d71d3c91eaf9226e41445e37b87cf3",
    },
    "model.safetensors.index.json": {
        "bytes": 58362,
        "sha256": "6c1485a886bfe8030018d8a961951f000439a390aa2af59ab1a959356a0e816e",
    },
    "config.json": {
        "bytes": 2211,
        "sha256": "a1d311f096e2a7df83985874e21bdf4478e90823f6331786b14b3ae43f27b233",
    },
    "tokenizer.json": {
        "bytes": 11422650,
        "sha256": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    },
    "tokenizer_config.json": {
        "bytes": 720,
        "sha256": "f75cf0b5ad1a43e59e36fda8e85cf3b33f7838eb10b8f92cadd22321528ab20a",
    },
    "chat_template.jinja": {
        "bytes": 4168,
        "sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
    },
    "generation_config.json": {
        "bytes": 187,
        "sha256": "d65705d44f237c3bde24c405437a7467c67a2d4dbefe9f3e3632f613741771c6",
    },
    "training_args.bin": {
        "bytes": 7480,
        "sha256": "bd8b8be3f7f649b1b842a471b9dffd261c914ebf73f63b542ee87061f314a0a4",
    },
}

RUNTIME_FILES = (
    Path("/fs_mol/cxq/Xmaster_AgentRL/Open-AgentRL/recipe/nmr_matching_agent/nmr_matching_runtime.py"),
    Path("/fs_mol/cxq/Xmaster_AgentRL/Open-AgentRL/recipe/nmr_matching_agent/named_smarts.py"),
    Path("/fs_mol/cxq/SpecMaster_jp/perturbation_generator/spectral_scorer.py"),
    Path("/fs_mol/cxq/SpecMaster_jp/perturbation_generator/nmr_predictor.py"),
    Path("/fs_mol/cxq/Xmaster_AgentRL/Open-AgentRL/recipe/nmr_matching_agent/task_input.py"),
    Path("/fs_mol/cxq/Xmaster_AgentRL/Open-AgentRL/verl/tools/nmr_matching_tools.py"),
)

KEY_RULE = (
    "Lookup uses the runtime order: the raw candidate SMILES, then "
    "_predictor_canonical(smiles) as a cache key, then the first cache key whose "
    "_predictor_canonical equals that form. A first-wins canonical index is the same "
    "result as the scan. Remote prediction is not part of this audit."
)


class PredictorPolicyError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_paths() -> None:
    for path in (
        "/fs_mol/cxq/SpecMaster_jp/perturbation_generator",
        "/fs_mol/cxq/Xmaster_AgentRL/Open-AgentRL",
    ):
        if path not in sys.path:
            sys.path.insert(0, path)


def predictor_canonical():
    _import_paths()
    from nmr_predictor import _canonical

    return _canonical


def first_wins_index(cache: Mapping[str, Any], canonical: Lookup) -> dict[str, Any]:
    index: dict[str, Any] = {}
    for key, value in cache.items():
        if not isinstance(key, str):
            continue
        form = canonical(key)
        if form and form not in index:
            index[form] = value
    return index


def lookup_cached_prediction(
    smiles: str,
    cache: Mapping[str, Any],
    canonical: Lookup | None,
    index: Mapping[str, Any] | None = None,
) -> tuple[Any, str]:
    """Follow NmrMatchingRuntime._resolve_prediction without the remote branch."""
    if cache.get(smiles) is not None:
        return cache.get(smiles), "direct"
    if canonical is None or not isinstance(smiles, str):
        return None, "missing"
    form = canonical(smiles)
    if not form:
        return None, "missing"
    if cache.get(form) is not None:
        return cache.get(form), "canonical_key"
    if index is not None:
        found = index.get(form)
        if found is not None:
            return found, "canonical_rescan"
        return None, "missing"
    for key, value in cache.items():
        if isinstance(key, str) and canonical(key) == form:
            return value, "canonical_rescan"
    return None, "missing"


def finite_shift(value: Any) -> bool:
    """A shift the runtime passes to float() without changing its meaning.

    Booleans are rejected even though bool is a subclass of int. NaN and
    infinity are rejected. Strings and objects are not coerced.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def _peak_list_state(value: Any, *, observed: bool) -> str:
    """Classify one nucleus the way spectral_match consumes it.

    Missing or an empty list is a gap only when that nucleus was observed.
    A non-empty list is validated even when the nucleus was not observed,
    because a bad element would be read if that list is later paired with
    observations. One bad element rejects the list; bad peaks are not dropped.
    """
    if value is None:
        return "gap" if observed else "empty"
    if not isinstance(value, list):
        return "invalid"
    if not value:
        return "gap" if observed else "empty"
    if all(finite_shift(item) for item in value):
        return "ok"
    return "invalid"


def classify_prediction(prediction: Any, task: Mapping[str, Any]) -> str:
    if prediction is None:
        return "missing"
    if not isinstance(prediction, dict):
        return "invalid_format"
    ok = prediction.get("ok")
    if ok is False:
        return "ok_false"
    if ok is not True:
        return "invalid_format"
    carbon = _peak_list_state(prediction.get("c_peaks"), observed=bool(task.get("c_nmr_peaks")))
    hydrogen = _peak_list_state(prediction.get("h_peaks"), observed=bool(task.get("h_nmr_peaks")))
    if carbon == "invalid" or hydrogen == "invalid":
        return "invalid_format"
    if carbon == "gap" or hydrogen == "gap":
        return "nucleus_gap"
    return "success"


def summarize_coverage(
    rows: Sequence[Mapping[str, Any]],
    cache: Mapping[str, Any],
    canonical: Lookup | None,
) -> dict[str, Any]:
    index = first_wins_index(cache, canonical) if canonical is not None else {}
    row_counts: Counter[str] = Counter()
    unique: dict[str, str] = {}
    for row in rows:
        task = row["task"]
        smiles = task["candidate_smiles"]
        prediction, _via = lookup_cached_prediction(smiles, cache, canonical, index)
        status = classify_prediction(prediction, task)
        row_counts[status] += 1
        unique.setdefault(smiles, status)
    unique_counts = Counter(unique.values())
    return {
        "rows": len(rows),
        "row_counts": dict(row_counts),
        "unique_candidates": len(unique),
        "unique_counts": dict(unique_counts),
        "network_requests": 0,
    }


def cache_only_decision(statuses: Sequence[str]) -> dict[str, Any]:
    shortfall = [status for status in statuses if status != "success"]
    return {
        "strategy": "cache_only",
        "selected_for_formal_run": False,
        "ready": not shortfall,
        "refused_before_inference": bool(shortfall),
        "reason": "cache_only_shortfall" if shortfall else "cache_covers_required_predictions",
        "shortfall_count": len(shortfall),
        "network_requests": 0,
    }


def online_on_miss(
    smiles: str,
    task: Mapping[str, Any],
    cache: Mapping[str, Any],
    policy: Mapping[str, Any],
    stub,
    canonical: Lookup | None,
) -> dict[str, Any]:
    """Dispatch a stub only after an explicit online-on-miss selection.

    A non-stub backend is refused. This function does not call the network.
    """
    if policy.get("selected") != "online_on_miss" or policy.get("enabled") is not True:
        raise PredictorPolicyError("online_on_miss was not explicitly selected")
    if policy.get("backend") != "stub":
        return {
            "strategy": "online_on_miss",
            "refused": True,
            "reason": "backend_model_version_pending",
            "backend": policy.get("backend"),
            "dispatched": False,
            "network_requests": 0,
            "stub_calls": 0,
        }
    prediction, via = lookup_cached_prediction(smiles, cache, canonical)
    status = classify_prediction(prediction, task)
    if status == "success":
        return {
            "strategy": "online_on_miss",
            "refused": False,
            "source": via,
            "status": status,
            "dispatched": False,
            "network_requests": 0,
            "stub_calls": 0,
        }
    params = {
        "solvent": policy.get("solvent"),
        "timeout_s": policy.get("timeout_s"),
        "backend_version": policy.get("backend_version"),
    }
    stub.predict(smiles, **params)
    return {
        "strategy": "online_on_miss",
        "refused": False,
        "source": "stub",
        "status": status,
        "dispatched": True,
        "params": params,
        "network_requests": 0,
        "stub_calls": 1,
    }


def _observed_task() -> dict[str, Any]:
    return {
        "candidate_smiles": "CCO",
        "c_nmr_peaks": [{"delta (ppm)": 57.8}],
        "h_nmr_peaks": [],
        "nmr_solvent": "CDCl3",
        "nmr_frequency": "400 MHz",
        "nmr_frequency_nucleus": "1H",
        "experimental_total_nH": 0,
    }


def peak_contract_cases() -> dict[str, Any]:
    """Synthetic cache values checked with the same rule cache_only uses."""
    task = _observed_task()
    samples = [
        ("empty_object", {"ok": True, "c_peaks": [{}], "h_peaks": []}),
        ("string", {"ok": True, "c_peaks": ["bad"], "h_peaks": []}),
        ("nan", {"ok": True, "c_peaks": [float("nan")], "h_peaks": []}),
        ("infinity", {"ok": True, "c_peaks": [float("inf")], "h_peaks": []}),
        ("bool", {"ok": True, "c_peaks": [True], "h_peaks": []}),
        ("wrong_container", {"ok": True, "c_peaks": {"ppm": 57.8}, "h_peaks": []}),
        ("required_empty", {"ok": True, "c_peaks": [], "h_peaks": []}),
        ("other_nucleus_bad", {"ok": True, "c_peaks": [57.8], "h_peaks": [{}]}),
        ("legal", {"ok": True, "c_peaks": [57.8], "h_peaks": []}),
        ("zero_negative_duplicate", {"ok": True, "c_peaks": [0, -1.5, -1.5], "h_peaks": []}),
        ("unobserved_missing", {"ok": True, "c_peaks": [57.8]}),
        ("ok_false", {"ok": False, "c_peaks": [57.8], "h_peaks": []}),
    ]
    cases = []
    for name, prediction in samples:
        status = classify_prediction(prediction, task)
        decision = cache_only_decision([status])
        cases.append({
            "name": name,
            "status": status,
            "cache_only_ready": decision["ready"],
            "refused_before_inference": decision["refused_before_inference"],
            "network_requests": decision["network_requests"],
        })
    runtime = {}
    for name, peaks in (
        ("legal", [57.8]),
        ("empty_object", [{}]),
        ("string", ["bad"]),
        ("nan", [float("nan")]),
    ):
        try:
            observed = spectral_match_without_prediction(task, {"CCO": {"ok": True, "c_peaks": peaks, "h_peaks": []}})
            runtime[name] = {"raised": None, "similarity": observed["similarity"], "ok": observed["ok"], "network_requests": observed["network_requests"]}
        except Exception as exc:
            runtime[name] = {"raised": type(exc).__name__, "network_requests": 0}
    return {
        "task": {"candidate_smiles": "CCO", "c_observed": True, "h_observed": False},
        "cases": cases,
        "runtime": runtime,
        "network_requests": 0,
        "formal_strategy_selected": False,
    }


def spectral_match_without_prediction(task: Mapping[str, Any], cache: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Call the real runtime with remote prediction left off."""
    _import_paths()
    import nmr_predictor
    from recipe.nmr_matching_agent.nmr_matching_runtime import NmrMatchingRuntime

    calls = {"network": 0}
    original = nmr_predictor.predict_nmr_peaks

    def _blocked(*_args, **_kwargs):
        calls["network"] += 1
        raise RuntimeError("network prediction request")

    nmr_predictor.predict_nmr_peaks = _blocked
    try:
        runtime = NmrMatchingRuntime(dict(task), prediction_cache=dict(cache or {}), allow_remote_predict=False)
        observation, extra = runtime._handle_spectral_match({})
    finally:
        nmr_predictor.predict_nmr_peaks = original
    return {
        "similarity": observation.get("similarity"),
        "ok": observation.get("ok"),
        "note": observation.get("note"),
        "pred_ok": extra.get("pred_ok"),
        "allow_remote_predict": False,
        "network_requests": calls["network"],
        "measured_low_similarity": False,
    }


def cite_locked_weights() -> dict[str, Any]:
    """Cite the accepted hashes when both copies still have the recorded sizes."""
    files = []
    changed = []
    for name in WEIGHT_FILES:
        recorded = RECORDED_WEIGHTS[name]
        copies = {}
        for label, root in (("root", A0_ROOT), ("checkpoint", A0_CHECKPOINT)):
            path = root / name
            size = path.stat().st_size
            copies[label] = {"path": str(path), "bytes": size, "size_matches_recorded": size == recorded["bytes"]}
            if size != recorded["bytes"]:
                changed.append(f"{label}:{name}")
        files.append({
            "name": name,
            "sha256": recorded["sha256"],
            "recomputed_this_round": False,
            "copies": copies,
        })
    return {
        "status": "size_mismatch_rehash_required" if changed else "cited_from_independent_review",
        "changed": changed,
        "selected_load_path": str(A0_ROOT),
        "files": files,
        "note": "This repair checked recorded byte sizes and did not recompute the weight hashes.",
    }


def runtime_dependency_manifest() -> dict[str, Any]:
    _import_paths()
    from recipe.nmr_matching_agent.standalone_infer_matching import load_tools

    files = []
    for path in RUNTIME_FILES:
        files.append({"path": str(path), "sha256": file_sha256(path), "bytes": path.stat().st_size})
    signature = inspect.signature(load_tools)
    return {
        "files": files,
        "task_input_contract": "recipe.nmr_matching_agent.task_input.TASK_FIELDS",
        "tool_adapter": "verl.tools.nmr_matching_tools.NmrMatchingTool",
        "numeric_defaults": {
            "source": "NmrMatchingRuntime.__init__ code defaults",
            "selected_as_formal_experiment_policy": False,
            "sigma_c": 5.0,
            "sigma_h": 0.3,
            "h_tolerance": 2,
            "runtime_allow_remote_predict": False,
        },
        "allow_remote_predict": {
            "production_load_tools_default": signature.parameters["allow_remote_predict"].default,
            "a0_profile_cpu_safety_default_when_tools_absent": False,
            "formal_policy_selected": None,
            "note": "The A0 CPU-safe false value is not the chosen formal experiment policy.",
        },
        "prediction_cache_path": str(PREDICTION_CACHE),
        "predictor_backend": {
            "model_version": "unknown/pending",
            "model_version_source": "not present in the client",
            "client_file_hash_is_model_version": False,
            "selected_backend": None,
            "endpoint_binding": "pending",
            "code_default_endpoint_present": True,
            "code_default_endpoint_selected_for_this_repair": False,
            "timeout_default_s": 60,
            "max_workers_default": 16,
            "credential_recorded": False,
        },
        "network_requests": 0,
    }


def readiness_flags(
    *,
    asset_lock_ok: bool,
    data_integrity_ok: bool,
    synthetic_contract_ok: bool,
    cache_complete: bool,
    strategy_selected: bool,
    backend_bound: bool,
) -> dict[str, Any]:
    reasons = []
    if not cache_complete:
        reasons.append("the frozen development candidates do not all have a valid cached prediction")
    if not strategy_selected:
        reasons.append("neither cache_only nor online_on_miss is selected")
    if not backend_bound:
        reasons.append("the predictor backend model version is unknown/pending and online refill is not enabled")
    ready = bool(
        asset_lock_ok
        and data_integrity_ok
        and synthetic_contract_ok
        and cache_complete
        and strategy_selected
        and backend_bound
    )
    return {
        "asset_lock_ok": asset_lock_ok,
        "data_integrity_ok": data_integrity_ok,
        "synthetic_contract_ok": synthetic_contract_ok,
        "real_inference_ready": ready,
        "real_inference_ready_reasons": reasons,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    from matching_evaluator import loads_strict

    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(loads_strict(line))
    return rows


def audit_frozen_cache(frozen: Path, cache_path: Path | None = None) -> dict[str, Any]:
    path = Path(cache_path or PREDICTION_CACHE)
    from matching_evaluator import loads_strict

    cache = loads_strict(path.read_text(encoding="utf-8"))
    canonical = predictor_canonical()
    splits = {}
    for split in ("search-dev", "gate-dev"):
        rows = _read_jsonl(frozen / split / "model_inputs.jsonl")
        splits[split] = summarize_coverage(rows, cache, canonical)
    search_rows = _read_jsonl(frozen / "search-dev" / "model_inputs.jsonl")
    index = first_wins_index(cache, canonical)
    example = None
    for row in search_rows:
        prediction, via = lookup_cached_prediction(row["task"]["candidate_smiles"], cache, canonical, index)
        if classify_prediction(prediction, row["task"]) != "missing":
            continue
        observed = spectral_match_without_prediction(row["task"], cache)
        example = {
            "split": "search-dev",
            "pair_id": row.get("pair_id"),
            "record_id": row.get("record_id"),
            "lookup": via,
            "runtime": observed,
        }
        break
    search = splits["search-dev"]
    gate = splits["gate-dev"]
    expected = {
        "search-dev": {"rows_success": 17, "unique": 1907, "unique_success": 16, "unique_missing": 1891},
        "gate-dev": {"rows_success": 13, "unique": 1926, "unique_success": 13, "unique_missing": 1913},
    }
    matches_review = (
        search["rows"] == 2000
        and search["row_counts"].get("success") == expected["search-dev"]["rows_success"]
        and search["unique_candidates"] == expected["search-dev"]["unique"]
        and search["unique_counts"].get("success") == expected["search-dev"]["unique_success"]
        and search["unique_counts"].get("missing") == expected["search-dev"]["unique_missing"]
        and gate["rows"] == 2000
        and gate["row_counts"].get("success") == expected["gate-dev"]["rows_success"]
        and gate["unique_candidates"] == expected["gate-dev"]["unique"]
        and gate["unique_counts"].get("success") == expected["gate-dev"]["unique_success"]
        and gate["unique_counts"].get("missing") == expected["gate-dev"]["unique_missing"]
    )
    return {
        "cache_path": str(path),
        "cache_bytes": path.stat().st_size,
        "cache_sha256": file_sha256(path),
        "cache_sha256_recomputed_this_round": True,
        "key_normalization": KEY_RULE,
        "peak_contract": (
            "ok must be boolean True. c_peaks and h_peaks must be lists of finite "
            "non-bool numbers. NaN, Infinity, booleans, strings, and empty objects "
            "are invalid_format. An observed nucleus with an empty list is nucleus_gap. "
            "ok false and a total cache miss stay separate and are not low similarity."
        ),
        "splits": splits,
        "matches_independent_review_counts": matches_review,
        "missing_cache_runtime_example": example,
        "network_requests": 0 if example is None else example["runtime"]["network_requests"],
        "samples_sent_to_improver": 0,
        "smoke_sampling_changed": False,
    }
