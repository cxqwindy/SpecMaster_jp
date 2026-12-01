"""CPU harness for the step 03A four-tool baseline.

This module reads the frozen 02B-3 directory and writes only under a caller-supplied
directory. It does not load A0 weights, call a predictor, or score search-dev.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from matching_evaluator import (
    CONFIG_SCHEMA,
    DATASET_SCHEMA,
    EVALUATOR_VERSION,
    GOLD_SCHEMA,
    INVALID_POLICY,
    PREDICTION_SCHEMA,
    PRIMARY_METRIC,
    RUN_SCHEMA,
    canonical_json,
    check_gold_sidecar,
    dump_json,
    load_config,
    load_json,
    prepare_dataset,
    sha256_text,
    source_group_for_parent,
    validate_task,
)
from step_02a_fingerprints import structure_keys
from step_03a_identity import require_pair_id, require_record_id, require_run_id
from step_03a_profile import (
    A0_CHECKPOINT,
    A0_PROFILE,
    A0_ROOT,
    A0_TRAINING_JSON,
    A0_TRAINING_YAML,
    A0_VAL_JSON,
    BUILD_COMMIT,
    COMPARED_SMALL_FILES,
    FROZEN_DIR,
    GENERATION,
    HISTORICAL_SYSTEM_SHA256,
    HISTORICAL_TOOLS_SHA256,
    HISTORICAL_TRAINING_FILE_SHA256,
    LF_HEAD,
    LF_ROOT,
    LOGICAL_DATA_SHA256,
    OA_PARENT,
    OA_ROOT,
    PREDICTION_CACHE,
    REPO,
    TOOL_NAMES,
    TOOL_SOURCE,
    WEIGHT_FILES,
    effective_profile,
    load_prompt_module,
    prompt_diff,
    sha256_bytes,
)

import nmr_lossless_task  # noqa: F401  # inserts the Open-AgentRL path

SPLITS = ("search-dev", "gate-dev")
REFUSED_SPLITS = frozenset({"gate-dev", "test", "test_2000"})
SYNTHETIC_VERSION = "synthetic-fixture.step03a"
ANSWER_YES = '<answer>{"final_answer": "Yes", "confidence": 0.5, "key_evidence": "count"}</answer>'
ANSWER_NO = '<answer>{"final_answer": "No", "confidence": 0.5, "key_evidence": "count"}</answer>'
TOOL_CALL = '<tool_call>{"name": "count_atoms", "arguments": {"element": "C"}}</tool_call>'
PROSE_YES = "The spectrum matches, so the answer is Yes."
FIFTH_CALL = '<tool_call>{"name": "peak_assignment", "arguments": {}}</tool_call>'


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _ownership_set_hash(rows: Sequence[tuple[str, str, str]]) -> str:
    digest = hashlib.sha256()
    for split, token, register in rows:
        digest.update(split.encode("utf-8"))
        digest.update(b"\0")
        digest.update(token.encode("utf-8"))
        digest.update(b"\0")
        digest.update(register.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _task_fields() -> tuple[str, ...]:
    from recipe.nmr_matching_agent.task_input import TASK_FIELDS

    return TASK_FIELDS


def physical_task(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the physical task fields. Gold, paths, and pair ids stay outside."""
    task = raw["task"] if isinstance(raw.get("task"), Mapping) else raw
    return {key: task[key] for key in _task_fields() if key in task}


def changed_task_is_rejected(manifest: Mapping[str, Any], manifest_path: Path) -> list[dict[str, str]]:
    """A task edit that leaves the stored hashes untouched is an integrity error."""
    edited = json.loads(json.dumps(manifest))
    edited["records"][0]["task"]["candidate_smiles"] = str(edited["records"][0]["task"]["candidate_smiles"]) + "C"
    _prepared, errors = prepare_dataset(edited, manifest_path, verify_hash=True)
    return errors


def preflight(frozen: Path | None = None) -> dict[str, Any]:
    """Re-hash the frozen 02B-3 binding. The prepared flag is not consulted."""
    root = Path(frozen or FROZEN_DIR)
    errors: list[dict[str, str]] = []
    parts = load_json(root / "logical_parts.json")
    logical = sha256_text(canonical_json(parts))
    if logical != LOGICAL_DATA_SHA256:
        errors.append({"code": "logical_hash", "detail": logical})
    ownership_path = root / "ownership.jsonl"
    ownership_sha = file_sha256(ownership_path)
    if ownership_sha != parts.get("ownership_file_sha256"):
        errors.append({"code": "ownership_file_hash", "detail": ownership_sha})
    ownership_rows = []
    with ownership_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            ownership_rows.append((row["assignment"], row["structure_token"], row["register"]))
    ownership_set = _ownership_set_hash(ownership_rows)
    if ownership_set != parts.get("ownership_set_sha256"):
        errors.append({"code": "ownership_set_hash", "detail": ownership_set})
    protocol = load_json(root / "dataset_protocol.json")
    if protocol.get("purpose") != "real_development_dataset":
        errors.append({"code": "purpose", "detail": str(protocol.get("purpose"))})
    effective = load_json(root / "effective_config.json")
    expected_config = effective.get("evaluator_config_sha256")
    pair_zero = {}
    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            errors.append({"code": "split_missing", "detail": split})
            pair_zero[split] = False
            continue
        ref = load_json(split_dir / "ownership_ref.json")
        if ref.get("sha256") != ownership_sha or ref.get("ownership_set_sha256") != parts.get("ownership_set_sha256"):
            errors.append({"code": "ownership_ref", "detail": split})
        expected_files = parts["splits"][split]["files"]
        for name, expected in expected_files.items():
            got = file_sha256(split_dir / name)
            if got != expected:
                errors.append({"code": "split_file_hash", "detail": f"{split}/{name}"})
        pairs = load_json(split_dir / "pair_to_record.json")
        if sha256_text(canonical_json(pairs)) != parts["splits"][split]["pair_to_record_sha256"]:
            errors.append({"code": "pair_map_hash", "detail": split})
        ordered = pairs.get("ordered") or []
        if not ordered or ordered[0].get("pair_id") != 0:
            errors.append({"code": "pair_id_zero", "detail": split})
        if pairs.get("pair_to_record", {}).get("0") != ordered[0].get("record_id"):
            errors.append({"code": "pair_id_zero_map", "detail": split})
        pair_zero[split] = ordered[0].get("pair_id") == 0
        manifest_path = split_dir / "dataset_manifest.json"
        manifest = load_json(manifest_path)
        prepared, prep_errors = prepare_dataset(manifest, manifest_path, verify_hash=True)
        errors.extend({"code": item["code"], "detail": f"{split}: {item['detail']}"} for item in prep_errors)
        if prepared is not None:
            gold_sha, gold_errors = check_gold_sidecar(load_json(split_dir / "gold_sidecar.json"), prepared, verify_hash=True)
            errors.extend({"code": item["code"], "detail": f"{split}: {item['detail']}"} for item in gold_errors)
            if gold_sha != parts["splits"][split]["gold_content_sha256"]:
                errors.append({"code": "gold_content_hash", "detail": split})
            if prepared["content_sha256"] != parts["splits"][split]["dataset_content_sha256"]:
                errors.append({"code": "dataset_content_hash", "detail": split})
            record_ids = {row["record_id"] for row in prepared["records"]}
            mapped = set(pairs["pair_to_record"].values())
            if mapped != record_ids:
                errors.append({"code": "pair_map_coverage", "detail": split})
        config = load_config(load_json(split_dir / "config.json"))
        if config["example_status"] is not None or config["promotion"]["enabled"] is not False:
            errors.append({"code": "config_binding", "detail": split})
        if config["content_sha256"] != expected_config:
            errors.append({"code": "protocol_config_hash", "detail": split})
        model_rows = _read_jsonl(split_dir / "model_inputs.jsonl")
        if prepared is not None and len(model_rows) != len(prepared["records"]):
            errors.append({"code": "model_input_count", "detail": split})
        for row in model_rows:
            task = row.get("task") or {}
            leaked = [key for key in task if key not in _task_fields()]
            if leaked or "pair_id" in task or "gold_label" in task:
                errors.append({"code": "gold_in_model_input", "detail": split})
                break
    return {
        "ok": not errors,
        "frozen_dir": str(root),
        "logical_data_sha256": logical,
        "ownership_file_sha256": ownership_sha,
        "ownership_set_sha256": ownership_set,
        "pair_id_zero": pair_zero,
        "errors": errors,
        "prepared_flag_used": False,
        "model_loaded": False,
        "predictor_called": False,
    }


def _classify_token(token: str) -> tuple[str, str | None, str | None]:
    smiles = token.split("canonical:", 1)[1] if token.startswith("canonical:") else token
    keys = structure_keys(smiles)
    if keys.get("status") != "parsed":
        return "unparsed", None, keys.get("error")
    if keys.get("error"):
        return "failed", None, str(keys["error"]).split(":", 1)[0]
    if not keys.get("scaffold"):
        return "empty", None, None
    return "nonempty", keys["scaffold"], None


def _scaffold_view(tokens: set[str]) -> dict[str, Any]:
    kinds: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    nonempty = set()
    with_none = set()
    failed_tokens = []
    for token in tokens:
        kind, scaffold, error = _classify_token(token)
        kinds[kind] += 1
        if kind == "nonempty" and scaffold is not None:
            nonempty.add(scaffold)
            with_none.add(scaffold)
        else:
            with_none.add(None)
            if kind == "failed":
                failed_tokens.append({"token": token, "error": error})
                if error:
                    errors[error] += 1
    return {
        "structures": len(tokens),
        "kinds": dict(kinds),
        "nonempty_scaffolds": len(nonempty),
        "none_bucket": kinds["empty"] + kinds["failed"] + kinds["unparsed"],
        "empty_scaffolds": kinds["empty"],
        "computation_failures": kinds["failed"],
        "unparsed": kinds["unparsed"],
        "failure_errors": dict(errors),
        "failed_tokens": failed_tokens,
        "_nonempty": nonempty,
        "_with_none": with_none,
    }


def audit_addendum(frozen: Path | None = None) -> dict[str, Any]:
    """Restate the two report-wording issues without editing the frozen samples."""
    root = Path(frozen or FROZEN_DIR)
    prior = load_json(root / "split_audit.json")
    views = {}
    spectra: dict[str, dict[str, list[str]]] = {}
    for split in SPLITS:
        parents = set()
        candidates = set()
        for row in _read_jsonl(root / split / "input_sidecars.jsonl"):
            parents.add(row["structure_token"])
            candidates.add(row["candidate_token"])
        views[split] = {
            "source": _scaffold_view(parents),
            "candidate_union": _scaffold_view(parents | candidates),
        }
        raw, norm, shift = [], [], []
        for row in _read_jsonl(root / split / "source_records.jsonl"):
            raw.append(row["spectrum_raw_hash"])
            norm.append(row["spectrum_norm_hash"])
            shift.append(row["shift_sequence_hash"])
        by_record = {row["record_id"]: row["task"] for row in _read_jsonl(root / split / "model_inputs.jsonl")}
        projected = []
        for row in _read_jsonl(root / split / "source_records.jsonl"):
            task = by_record[row["record_ids"][0]]
            body = {key: value for key, value in task.items() if key != "candidate_smiles"}
            projected.append(sha256_text(canonical_json(body)))
        spectra[split] = {"raw": raw, "normalized": norm, "shift": shift, "projected": projected}
    search_source = views["search-dev"]["source"]
    gate_source = views["gate-dev"]["source"]
    search_union = views["search-dev"]["candidate_union"]
    gate_union = views["gate-dev"]["candidate_union"]

    def _public(view: Mapping[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in view.items() if not key.startswith("_")}

    def _family(name: str) -> dict[str, Any]:
        left = spectra["search-dev"][name]
        right = spectra["gate-dev"][name]
        return {
            "name": name,
            "denominator": "one hash per source parent",
            "search_dev_rows": len(left),
            "gate_dev_rows": len(right),
            "search_dev_distinct": len(set(left)),
            "gate_dev_distinct": len(set(right)),
            "cross_split_intersection": len(set(left) & set(right)),
        }

    return {
        "protocol": "step_03a.audit_addendum.v1",
        "frozen_dir": str(root),
        "frozen_files_modified": False,
        "rpt1": {
            "issue": (
                "step_02b3 intersection_count puts None inside the scaffold set. "
                "The reported source intersection 37 is 36 nonempty scaffolds plus one shared None. "
                "The reported candidate-union intersection 172 is 171 nonempty scaffolds plus one shared None."
            ),
            "prior_split_audit_scaffold_intersection_including_none": prior.get("scaffold_intersection"),
            "source_nonempty_intersection": len(search_source["_nonempty"] & gate_source["_nonempty"]),
            "source_intersection_including_shared_none": len(search_source["_with_none"] & gate_source["_with_none"]),
            "candidate_union_nonempty_intersection": len(search_union["_nonempty"] & gate_union["_nonempty"]),
            "candidate_union_intersection_including_shared_none": len(search_union["_with_none"] & gate_union["_with_none"]),
            "per_split": {split: {label: _public(view) for label, view in views[split].items()} for split in SPLITS},
            "note": (
                "An acyclic empty scaffold and a scaffold computation failure are separate. "
                "Not every None is a failure. Those structures stay in the dataset."
            ),
        },
        "rpt2": {
            "issue": (
                "split_statistics field raw_spectrum_hashes stores spectrum_norm_hash. "
                "Normalized spectra are not raw spectra. Matching shift sequences are not a reason to merge raw spectra."
            ),
            "prior_field_name": "raw_spectrum_hashes",
            "prior_field_actually_stores": "spectrum_norm_hash",
            "prior_raw_spectrum_cross_split": prior.get("raw_spectrum_cross_split"),
            "families": {name: _family(name) for name in ("raw", "normalized", "projected", "shift")},
        },
    }


def _safetensors_header(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        if size <= 0 or size > 100_000_000:
            raise ValueError(f"unexpected safetensors header length {size}")
        return json.loads(handle.read(size))


def _header_report(path: Path, weight_map: Mapping[str, str]) -> dict[str, Any]:
    header = _safetensors_header(path)
    names = set(header) - {"__metadata__"}
    expected = {tensor for tensor, filename in weight_map.items() if filename == path.name}
    return {
        "tensors": len(names),
        "expected_tensors": len(expected),
        "missing": sorted(expected - names),
        "extra": sorted(names - expected),
        "has_metadata": "__metadata__" in header,
        "name_sha256": sha256_text("\n".join(sorted(names))),
    }


def _training_prompt_report(path: Path) -> dict[str, Any]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    systems = set()
    tools = set()
    peak_rows = 0
    for row in rows:
        conversations = row.get("conversations") or []
        if conversations and conversations[0].get("from") == "system":
            systems.add(conversations[0].get("value"))
        tool_text = row.get("tools")
        if not isinstance(tool_text, str):
            tool_text = json.dumps(tool_text, ensure_ascii=False, sort_keys=True)
        tools.add(tool_text)
        if "peak_assignment" in json.dumps(row, ensure_ascii=False):
            peak_rows += 1
    system_sha = sha256_bytes(next(iter(systems))) if len(systems) == 1 and next(iter(systems)) is not None else None
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "rows": len(rows),
        "unique_system_strings": len(systems),
        "unique_tool_strings": len(tools),
        "system_sha256": system_sha,
        "peak_assignment_rows": peak_rows,
        "system_status": "verified" if system_sha == HISTORICAL_SYSTEM_SHA256 else "unresolved",
    }


def _file_record(path: Path, *, digest: str | None, status: str) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "bytes": stat.st_size,
        "sha256": digest,
        "hash_status": status,
        "inode": stat.st_ino,
    }


def asset_manifest(*, hash_weights: bool = False, scan_training: bool = False) -> dict[str, Any]:
    """Lock A0 only when the selected shards have full content hashes."""
    index = json.loads((A0_ROOT / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    files = []
    compared = []
    for name in WEIGHT_FILES:
        root_path = A0_ROOT / name
        ckpt_path = A0_CHECKPOINT / name
        large = name.endswith(".safetensors")
        do_hash = hash_weights or not large
        root_sha = file_sha256(root_path) if do_hash else None
        ckpt_sha = file_sha256(ckpt_path) if do_hash and ckpt_path.is_file() else None
        status = "verified" if do_hash else "metadata_only"
        files.append({"name": name, "root": _file_record(root_path, digest=root_sha, status=status), "checkpoint": _file_record(ckpt_path, digest=ckpt_sha, status=status) if ckpt_path.is_file() else None})
        if do_hash and ckpt_sha is not None:
            compared.append({"name": name, "equal": root_sha == ckpt_sha, "root_sha256": root_sha, "checkpoint_sha256": ckpt_sha})
    headers = {
        "model-00001-of-00002.safetensors": _header_report(A0_ROOT / "model-00001-of-00002.safetensors", weight_map),
        "model-00002-of-00002.safetensors": _header_report(A0_ROOT / "model-00002-of-00002.safetensors", weight_map),
    }
    header_ok = all(not item["missing"] and not item["extra"] for item in headers.values())
    trainer_root = A0_ROOT / "trainer_state.json"
    trainer_ckpt = A0_CHECKPOINT / "trainer_state.json"
    lock_names = {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    }
    compared_names = {item["name"] for item in compared}
    content_equal = hash_weights and lock_names <= compared_names and all(
        item["equal"] for item in compared if item["name"] in lock_names
    )
    weight_names = [item["name"] for item in compared if item["name"] in lock_names]
    full_weight_lock = hash_weights and content_equal and header_ok and all(item["root"]["sha256"] for item in files if item["name"].endswith(".safetensors"))
    unresolved = []
    if hash_weights and not content_equal:
        unresolved.append("root and checkpoint-61 weight, tokenizer, or config bytes differ")
    if not header_ok:
        unresolved.append("safetensors header does not match the index")
    if not hash_weights:
        unresolved.append("full shard hashes were not computed in this call")
    generation = json.loads((A0_ROOT / "generation_config.json").read_text(encoding="utf-8"))
    cache_record = None
    if PREDICTION_CACHE.is_file():
        cache_record = {
            "path": str(PREDICTION_CACHE),
            "bytes": PREDICTION_CACHE.stat().st_size,
            "sha256": file_sha256(PREDICTION_CACHE),
            "loaded_into_prompt": False,
            "refilled": False,
            "predictor_called": False,
            "policy": "register_and_read_only",
        }
    training = _training_prompt_report(A0_TRAINING_JSON) if scan_training else {
        "path": str(A0_TRAINING_JSON),
        "sha256": HISTORICAL_TRAINING_FILE_SHA256,
        "hash_status": "metadata_only_known_digest_not_recomputed",
        "system_sha256": HISTORICAL_SYSTEM_SHA256,
        "system_status": "verified_from_prior_extract",
    }
    val = _training_prompt_report(A0_VAL_JSON) if scan_training and A0_VAL_JSON.is_file() else {"path": str(A0_VAL_JSON), "hash_status": "not_scanned"}
    if scan_training and training.get("system_status") != "verified":
        unresolved.append("v6.1 training system prompt is not the expected single text")
    if scan_training and training.get("peak_assignment_rows"):
        unresolved.append("v6.1 training rows mention peak_assignment")
    try:
        import rdkit
        from rdkit import rdBase

        rdkit_version = rdBase.rdkitVersion
    except Exception as exc:  # pragma: no cover
        rdkit_version = f"unavailable: {type(exc).__name__}"
    diff = prompt_diff()
    selected = str(A0_ROOT) if full_weight_lock and not unresolved else None
    return {
        "profile": A0_PROFILE,
        "status": "verified" if selected else "metadata_only",
        "selection": {
            "candidate_root": str(A0_ROOT),
            "checkpoint": str(A0_CHECKPOINT),
            "selected_load_path": selected,
            "basis": (
                "Select the training output_dir when its weight, tokenizer, config, and "
                "generation_config bytes match checkpoint-61. trainer_state.json may differ "
                "by the final training-summary row. Accuracy and directory recency are not a basis."
            ),
            "unresolved": unresolved,
            "content_equal": content_equal if hash_weights else None,
        },
        "files": files,
        "comparisons": compared,
        "safetensors_headers": headers,
        "index_tensors": len(weight_map),
        "trainer_state": {
            "root_bytes": trainer_root.stat().st_size,
            "checkpoint_bytes": trainer_ckpt.stat().st_size,
            "difference": "root includes the final training-summary log row; checkpoint-61 stops at the eval row",
            "treated_as_weight_difference": False,
        },
        "generation_config_file": generation,
        "standalone_generation": GENERATION,
        "sampling_status": GENERATION["sampling_status"],
        "training_yaml_sha256": file_sha256(A0_TRAINING_YAML),
        "tool_source_sha256": file_sha256(TOOL_SOURCE),
        "training_prompt": training,
        "validation_prompt": val,
        "tools": {
            "names": list(TOOL_NAMES),
            "meaning": "Four tool names. Not a claim that every sample calls all four, or calls exactly four times.",
            "prompt_status": diff["historical_system_status"],
            "schema_inner_status": "verified",
            "schema_wrapper_status": "inferred",
            "rendered_prompt_status": "not_proven_identical",
        },
        "predictor": cache_record,
        "rdkit_version": rdkit_version,
        "git": {
            "open_agentrl_expected_parent": OA_PARENT,
            "llama_factory_expected_head": LF_HEAD,
            "note": "A git commit is not the full runtime while uncommitted framework edits exist. Those edits are hashed in worktree_preservation.json and are not the A0 weights.",
        },
        "weights_loaded": False,
        "accuracy_claim": None,
        "known_weight_names_compared": weight_names,
    }


class ScriptedTokenizer:
    """A CPU stand-in. It records the chat-template tools and returns a scripted string."""

    synthetic = True

    def __init__(self, script: Sequence[str]):
        self.script = list(script)
        self.calls = 0
        self.seen_tools: list[Any] = []
        self.seen_messages: list[Any] = []
        self.eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, tools=None):
        self.seen_messages.append(json.loads(json.dumps(messages)))
        self.seen_tools.append(None if tools is None else json.loads(json.dumps(tools)))
        return "SYNTHETIC-PROMPT"

    def __call__(self, prompt, return_tensors="pt"):
        class _Ids:
            shape = (1, 4)

        class _Batch(dict):
            def __init__(self):
                super().__init__()
                self["input_ids"] = _Ids()

            def to(self, device):
                return self

        return _Batch()

    def decode(self, ids, skip_special_tokens=False):
        text = self.script[self.calls]
        self.calls += 1
        return text


class ScriptedModel:
    synthetic = True
    device = "cpu"

    def generate(self, **kwargs):
        class _Out:
            def __getitem__(self, item):
                return self

        return _Out()


class ScriptedTool:
    synthetic = True

    def __init__(self, name: str):
        self.name = name
        self.created = 0
        self.executed = 0
        self.released = 0
        self.raw_prompts: list[Any] = []

    async def create(self, instance_id=None, create_kwargs=None, **_kwargs):
        self.created += 1
        self.raw_prompts.append(None if create_kwargs is None else create_kwargs.get("raw_prompt"))

    async def execute(self, instance_id, arguments):
        self.executed += 1

        class _Response:
            text = "{}"

        return _Response(), 0.0, {}

    async def release(self, instance_id):
        self.released += 1


def four_tools() -> dict[str, ScriptedTool]:
    return {name: ScriptedTool(name) for name in TOOL_NAMES}


def scored_fail_reason(fail_reason: str | None) -> str | None:
    """Keep the raw terminal. A rebuild error must not change the strict parse."""
    if isinstance(fail_reason, str) and fail_reason.startswith("evidence_rebuild:"):
        return None
    return fail_reason


def standalone_prediction(
    *,
    pair_id: Any,
    record_id: Any,
    run_id: Any,
    raw_final_text: str | None,
    fail_reason: str | None,
    observed_task_sha256: str | None,
    reconstructed_answer: str | None,
    tool_calls: int | None,
    elapsed_seconds: float | None,
) -> dict[str, Any]:
    """Adapt one terminal row. Illegal identities raise and are not coerced."""
    pair = require_pair_id(pair_id)
    record = require_record_id(record_id)
    run = require_run_id(run_id)
    row: dict[str, Any] = {
        "pair_id": pair,
        "_pair_id": pair,
        "record_id": record,
        "run_id": run,
        "_harness_run_id": run,
        "answer": "" if raw_final_text is None else raw_final_text,
        "fail_reason": scored_fail_reason(fail_reason),
        "observed_task_sha256": observed_task_sha256,
        "reconstructed_answer": reconstructed_answer,
    }
    cost = {}
    if tool_calls is not None:
        cost["tool_calls"] = tool_calls
    if elapsed_seconds is not None:
        cost["elapsed_seconds"] = elapsed_seconds
    if cost:
        row["cost"] = cost
    return row


def _import_agent():
    if str(OA_ROOT) not in sys.path:
        sys.path.insert(0, str(OA_ROOT))
    from recipe.nmr_matching_agent import standalone_infer_matching as agent

    return agent


def run_profile_case(
    case: Mapping[str, Any],
    script: Sequence[str],
    tools: Mapping[str, Any] | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    agent = _import_agent()
    tokenizer = ScriptedTokenizer(script)
    model = ScriptedModel() if model is None else model
    selected = dict(four_tools() if tools is None else tools)
    result = asyncio.run(agent.run_agent(
        tokenizer,
        model,
        physical_task(case),
        profile=A0_PROFILE,
        tools=selected,
    ))
    result["tokenizer"] = tokenizer
    result["tools"] = selected
    return result


def _synthetic_records() -> list[dict[str, Any]]:
    return [
        {"pair_id": 0, "record_id": "rec-0", "parent": "CCO", "candidate": "CCO", "gold": 1, "script": [TOOL_CALL, ANSWER_YES]},
        {"pair_id": 1, "record_id": "rec-1", "parent": "CCO", "candidate": "c1ccccc1", "gold": 0, "script": [ANSWER_NO]},
        {"pair_id": 2, "record_id": "rec-2", "parent": "CCCO", "candidate": "CCCO", "gold": 1, "script": [PROSE_YES]},
    ]


def _write_dataset(directory: Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    manifest_records = []
    for record in records:
        parent = str(record["parent"])
        manifest_records.append({
            "record_id": record["record_id"],
            "task": {
                "candidate_smiles": record["candidate"],
                "c_nmr_peaks": [{"delta (ppm)": 57.8}],
                "h_nmr_peaks": [{"delta": 1.2, "centroid": 1.2, "nH": 3, "category": "t"}],
                "nmr_solvent": "CDCl3",
                "nmr_frequency": "400 MHz",
                "nmr_frequency_nucleus": "1H",
                "experimental_total_nH": 3,
            },
            "gold_label": record["gold"],
            "source_group_id": source_group_for_parent(parent),
            "parent_gt_smiles": parent,
            "difficulty": None,
            "ambiguity": None,
        })
    dataset_id = "step03a.synthetic.fixture"
    manifest = {
        "schema_version": DATASET_SCHEMA,
        "dataset_id": dataset_id,
        "source_group_definition": {"id": "parent_gt_rdkit_isomeric_v1", "version": "step_02a.identity_token"},
        "records": manifest_records,
    }
    path = directory / "dataset_manifest.json"
    dump_json(path, manifest)
    prepared, errors = prepare_dataset(manifest, path, verify_hash=False)
    if prepared is None:
        raise RuntimeError(json.dumps(errors))
    manifest["content_sha256"] = prepared["content_sha256"]
    for raw, stamped in zip(manifest["records"], prepared["records"]):
        raw["task_sha256"] = stamped["task_sha256"]
    dump_json(path, manifest)
    prepared, errors = prepare_dataset(manifest, path, verify_hash=True)
    if prepared is None:
        raise RuntimeError(json.dumps(errors))
    gold = {
        "schema_version": GOLD_SCHEMA,
        "dataset_id": dataset_id,
        "records": [
            {
                "record_id": row["record_id"],
                "gold_label": row["gold_label"],
                "source_group_id": row["source_group_id"],
                "parent_gt_smiles": row["parent_gt_smiles"],
            }
            for row in prepared["records"]
        ],
    }
    gold_sha, gold_errors = check_gold_sidecar(gold, prepared, verify_hash=False)
    if gold_sha is None:
        raise RuntimeError(json.dumps(gold_errors))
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
    return {
        "dataset_id": dataset_id,
        "prepared": prepared,
        "gold_sha256": gold_sha,
        "config": load_config(config),
        "manifest": manifest,
    }


def _boundary_from_result(record: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    tokenizer = result["tokenizer"]
    tools = result["tools"]
    prompts = next(iter(tools.values())).raw_prompts
    schema = tokenizer.seen_tools[0] if tokenizer.seen_tools else []
    if prompts:
        user_sha = sha256_bytes(prompts[0][1]["content"])
        system_sha = sha256_bytes(prompts[0][0]["content"])
    else:
        user_sha = result.get("observed_task_sha256")
        system_sha = None
    return {
        "record_id": record["record_id"],
        "pair_id": record["pair_id"],
        "boundary_entered": bool(result["boundary_entered"]),
        "observed_task_sha256": result["observed_task_sha256"],
        "user_sha256": user_sha,
        "system_prompt_sha256": system_sha,
        "tool_schema_sha256": result["tool_schema_sha256"],
        "tool_names": [item["function"]["name"] for item in schema],
        "synthetic": True,
        "tool_create_attempts": result.get("tool_create_attempts"),
        "tool_creates": result.get("tool_creates"),
        "tool_execute_attempts": result.get("tool_execute_attempts"),
        "tool_executions": result.get("tool_executions"),
        "failure_stage": result.get("failure_stage"),
        "classified": result.get("classified"),
        "released": {name: getattr(tool, "released", None) for name, tool in tools.items()},
    }


def _run_manifest(bound: Mapping[str, Any], run_id: str, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": RUN_SCHEMA,
        "run_id": run_id,
        "dataset_id": bound["dataset_id"],
        "dataset_content_sha256": bound["prepared"]["content_sha256"],
        "gold_sidecar_sha256": bound["gold_sha256"],
        "evaluated_version": SYNTHETIC_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "config_sha256": bound["config"]["content_sha256"],
        "pair_to_record": {str(record["pair_id"]): record["record_id"] for record in records},
        "official_baseline_run": False,
        "not_an_official_c0_run": True,
        "purpose": "synthetic_cpu_fixture",
        "c0_executed": False,
        "c0_score": None,
        "model_loaded": False,
        "predictor_called": False,
    }


def _prediction_document(run_id: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": PREDICTION_SCHEMA,
        "profile": "standalone",
        "run_id": run_id,
        "official_c0_run": False,
        "predictions": list(rows),
    }


def evaluate_directory(directory: Path) -> int:
    report = directory / "evaluation_report.json"
    command = [
        sys.executable,
        "-B",
        str(REPO / "scripts" / "rsi" / "step_02b2_evaluate.py"),
        "evaluate",
        "--dataset",
        str(directory / "dataset_manifest.json"),
        "--gold",
        str(directory / "gold_sidecar.json"),
        "--run",
        str(directory / "run_manifest.json"),
        "--predictions",
        str(directory / "predictions.json"),
        "--config",
        str(directory / "config.json"),
        "--out",
        str(report),
    ]
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    completed = subprocess.run(command, cwd=REPO, env=env, text=True, capture_output=True)
    (directory / "evaluate_stdout.txt").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    return completed.returncode


def _apply_fault(directory: Path, fault: str, records: Sequence[Mapping[str, Any]]) -> None:
    predictions = load_json(directory / "predictions.json")
    run = load_json(directory / "run_manifest.json")
    rows = predictions["predictions"]
    if fault == "duplicate":
        rows.append(dict(rows[0]))
    elif fault == "missing":
        rows.pop()
    elif fault == "cross-run":
        rows[0]["run_id"] = "other-run"
        rows[0]["_harness_run_id"] = "other-run"
    elif fault == "pair-map":
        run["pair_to_record"]["0"] = records[1]["record_id"]
    elif fault == "config-hash":
        run["config_sha256"] = "0" * 64
    elif fault == "copied-observed":
        manifest = load_json(directory / "dataset_manifest.json")
        by_id = {row["record_id"]: row["task_sha256"] for row in manifest["records"]}
        for row in rows:
            row["observed_task_sha256"] = by_id[row["record_id"]]
        boundary = load_json(directory / "boundary_log.json")
        for item in boundary["records"]:
            item["boundary_entered"] = False
            item["observed_task_sha256"] = None
        dump_json(directory / "boundary_log.json", boundary)
    else:
        raise ValueError(fault)
    dump_json(directory / "predictions.json", predictions)
    dump_json(directory / "run_manifest.json", run)


def dry_run(directory: Path, fault: str | None = None) -> dict[str, Any]:
    """Read a synthetic model_inputs file through the shared execution entry."""
    from step_03a_execute import execute_model_inputs, write_model_inputs

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = _synthetic_records()
    bound = _write_dataset(directory, records)
    write_model_inputs(directory, records, bound["manifest"])
    run_id = "synthetic-" + uuid.uuid4().hex
    executed = execute_model_inputs(
        directory,
        run_id=run_id,
        scripts={row["record_id"]: row["script"] for row in records},
        dataset=bound,
    )
    if not executed["predictions_written"]:
        raise RuntimeError(json.dumps(executed["errors"]))
    if executed["merged_pair_ids"] != [0, 1, 2]:
        raise RuntimeError("merge lost a global pair id")
    if fault:
        _apply_fault(directory, fault, records)
    exit_code = evaluate_directory(directory)
    dump_json(directory / "fixture_manifest.json", {
        "purpose": "synthetic_cpu_fixture",
        "official_baseline_run": False,
        "not_an_official_c0_run": True,
        "c0_executed": False,
        "c0_score": None,
        "model_loaded": False,
        "predictor_called": False,
        "fault": fault,
        "evaluate_exit": exit_code,
    })
    return {"exit": exit_code, "run_id": run_id, "directory": str(directory)}


def invalid_battery(directory: Path) -> dict[str, Any]:
    """Score unrepaired terminal text. Reconstruction is stored and not parsed."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    samples = [
        ("multi", '<answer>{"final_answer":"Yes","confidence":0.5,"key_evidence":"a"}</answer><answer>{"final_answer":"No","confidence":0.5,"key_evidence":"b"}</answer>'),
        ("duplicate", '<answer>{"final_answer":"Yes","final_answer":"No","confidence":0.5,"key_evidence":"a"}</answer>'),
        ("unclosed", '<answer>{"final_answer":"Yes","confidence":0.5,"key_evidence":"a"}</answer><answer>{"final_answer":"No"'),
        ("truncated", '<answer>{"final_answer":"Yes","confidence":0.5'),
        ("prose", PROSE_YES),
    ]
    records = [
        {"pair_id": index, "record_id": f"bad-{index}", "parent": "CCO", "candidate": "CCO", "gold": 1, "script": []}
        for index in range(len(samples))
    ]
    bound = _write_dataset(directory, records)
    run_id = "synthetic-invalid-" + uuid.uuid4().hex
    rows = []
    for record, (name, raw) in zip(records, samples):
        row = standalone_prediction(
            pair_id=record["pair_id"],
            record_id=record["record_id"],
            run_id=run_id,
            raw_final_text=raw,
            fail_reason=None,
            observed_task_sha256=None,
            reconstructed_answer=ANSWER_YES,
            tool_calls=None,
            elapsed_seconds=None,
        )
        row["battery_case"] = name
        rows.append(row)
    dump_json(directory / "predictions.json", _prediction_document(run_id, rows))
    dump_json(directory / "run_manifest.json", _run_manifest(bound, run_id, records))
    dump_json(directory / "boundary_log.json", {
        "records": [
            {"record_id": record["record_id"], "pair_id": record["pair_id"], "boundary_entered": False, "observed_task_sha256": None}
            for record in records
        ],
        "synthetic": True,
    })
    exit_code = evaluate_directory(directory)
    return {"exit": exit_code, "directory": str(directory)}


def readiness(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    errors = []
    run = load_json(directory / "run_manifest.json")
    config = load_config(load_json(directory / "config.json"))
    predictions = load_json(directory / "predictions.json")
    boundary = load_json(directory / "boundary_log.json")
    if run.get("config_sha256") != config["content_sha256"]:
        errors.append("config_hash_mismatch")
    if run.get("not_an_official_c0_run") is not True or run.get("official_baseline_run") is not False:
        errors.append("synthetic_presented_as_c0")
    if predictions.get("official_c0_run") is not False:
        errors.append("predictions_presented_as_c0")
    prompt = load_prompt_module()
    expected_schema = sha256_bytes(json.dumps(prompt.a0_openai_tool_list(), ensure_ascii=False, sort_keys=True))
    expected_system = sha256_bytes(prompt.A0_V61_SYSTEM_PROMPT)
    by_record = {item["record_id"]: item for item in boundary["records"]}
    for row in predictions["predictions"]:
        item = by_record.get(row["record_id"])
        if item is None:
            errors.append("boundary_missing")
            continue
        if item.get("boundary_entered"):
            if row.get("observed_task_sha256") != item.get("observed_task_sha256"):
                errors.append("observed_not_from_boundary")
            if item.get("observed_task_sha256") != item.get("user_sha256"):
                errors.append("observed_not_user_message")
            if item.get("system_prompt_sha256") != expected_system:
                errors.append("system_prompt_mismatch")
            if item.get("tool_schema_sha256") != expected_schema:
                errors.append("tool_schema_mismatch")
            if item.get("tool_names") != list(TOOL_NAMES):
                errors.append("tool_allowlist_mismatch")
        elif row.get("observed_task_sha256") is not None:
            errors.append("observed_without_boundary")
    return {
        "ok": not errors,
        "errors": sorted(set(errors)),
        "official_c0_run": False,
        "model_loaded": False,
    }


def future_run(split: str, *, execute: bool = False) -> dict[str, Any]:
    """Describe a later search-dev run. This step never starts it."""
    if split in REFUSED_SPLITS or split != "search-dev":
        return {
            "executed": False,
            "refused": True,
            "reason": "step 03A refuses gate-dev, test, and test_2000 evaluation",
            "split": split,
            "model_loaded": False,
            "predictor_called": False,
        }
    if execute:
        return {
            "executed": False,
            "refused": True,
            "reason": "step 03A does not load a model, call a predictor, or emit development-set scores",
            "split": split,
            "gpu_would_be_required_in_a_later_step": True,
            "model_loaded": False,
            "predictor_called": False,
        }
    return {
        "executed": False,
        "refused": False,
        "plan_only": True,
        "reason": (
            "plan only. This command is not a connected baseline launch. "
            "Predictor coverage, cache policy, and preparation cost are pending."
        ),
        "split": "search-dev",
        "formal_baseline_command": False,
        "real_backend": "not_connected",
        "predictor_cache_plan": "pending",
        "preparation_cost": "pending",
        "gpu_would_be_required_if_executed_later": True,
        "model_loaded": False,
        "predictor_called": False,
    }


def preservation_report() -> dict[str, Any]:
    from step_02b3_dev import PRESERVED

    files = {}
    mismatches = []
    for group, spec in PRESERVED.items():
        root = Path(spec["root"])
        for relative, expected in spec["files"].items():
            got = file_sha256(root / relative)
            files[f"{group}:{relative}"] = {"sha256": got, "expected": expected, "match": got == expected}
            if got != expected:
                mismatches.append(f"{group}:{relative}")
    return {"mismatch_count": len(mismatches), "mismatches": mismatches, "files": files}


def run_plan(manifest: Mapping[str, Any]) -> dict[str, Any]:
    shard_hashes = {}
    for item in manifest.get("files") or []:
        if item["name"].endswith(".safetensors"):
            shard_hashes[item["name"]] = (item.get("root") or {}).get("sha256")
    return {
        "status": "not_executed",
        "step": "03B",
        "executed_in_03a": False,
        "formal_baseline_launchable": False,
        "command": (
            "No formal baseline command is connected. future-run remains a refusal or a plan, "
            "including future-run --split search-dev --execute. "
            "A search-dev run needs a selected predictor strategy, a GPU assignment, and a time budget."
        ),
        "commands": {
            "planned": "not connected",
            "real_backend": "not_connected",
            "executed_this_step": [
                "CPU cache-coverage audit",
                "synthetic model_inputs file entry",
                "identity rejection",
                "exception-boundary fixture",
            ],
        },
        "predictor_and_cache": {
            "status": "pending",
            "selected_strategy": None,
            "options_prepared_not_enabled": ["cache_only", "online_on_miss"],
            "preparation_cost": "pending",
            "note": (
                "Cache coverage is incomplete and no online refill is bound. "
                "future-run does not start the formal baseline."
            ),
        },
        "input": str(FROZEN_DIR / "search-dev" / "model_inputs.jsonl"),
        "output": "a new rsi_runs/step_03b_<Asia/Shanghai timestamp>/ directory",
        "weights": {
            "load_path": (manifest.get("selection") or {}).get("selected_load_path"),
            "shard_sha256": shard_hashes,
        },
        "profile": A0_PROFILE,
        "router": False,
        "tools": list(TOOL_NAMES),
        "generation": GENERATION,
        "smoke_sample": {
            "domain": "step_03b.smoke.v1",
            "rule": "Rank record_id by SHA-256 of the domain, a NUL, and the record_id. Take the first N in that order.",
            "n": None,
            "n_status": "pending",
        },
        "resources": {
            "known_host_hardware": "This host has 8x 80GB A100 devices. That is not an allocation for step 03B.",
            "gpu_assignment": "pending",
            "per_item_time_budget": "pending",
            "job_time_budget": "pending",
            "approved_budget": None,
        },
        "pending": [
            "GPU assignment",
            "per-item and job time budget",
            "smoke-sample size N",
            "predictor/cache strategy and preparation cost",
            "independent acceptance of this 03A repair",
        ],
    }


def source_manifest() -> dict[str, Any]:
    paths = [
        REPO / "scripts" / "rsi" / "step_03a_profile.py",
        REPO / "scripts" / "rsi" / "step_03a_identity.py",
        REPO / "scripts" / "rsi" / "step_03a_predictor.py",
        REPO / "scripts" / "rsi" / "step_03a_execute.py",
        REPO / "scripts" / "rsi" / "step_03a_baseline.py",
        REPO / "scripts" / "rsi" / "step_03a_prepare_baseline.py",
        REPO / "tests" / "test_step_03a_baseline.py",
        REPO / "tests" / "test_step_03a_fix.py",
        REPO / "tests" / "test_step_03a_fix2.py",
        OA_ROOT / "recipe" / "nmr_matching_agent" / "prompt.py",
        OA_ROOT / "recipe" / "nmr_matching_agent" / "standalone_infer_matching.py",
    ]
    return {
        "files": [{"path": str(path), "sha256": file_sha256(path)} for path in paths if path.is_file()],
        "specmaster_parent": BUILD_COMMIT,
        "open_agentrl_parent": OA_PARENT,
        "llama_factory_head": LF_HEAD,
        "host": socket.gethostname(),
    }


def write_static_reports(directory: Path, *, manifest: Mapping[str, Any], preflight_report: Mapping[str, Any], addendum: Mapping[str, Any]) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dump_json(directory / "a0_asset_manifest.json", manifest)
    dump_json(directory / "a0_profile.json", effective_profile())
    dump_json(directory / "prompt_diff.json", prompt_diff())
    dump_json(directory / "data_binding_report.json", preflight_report)
    dump_json(directory / "audit_addendum.json", addendum)
    dump_json(directory / "evaluator_adapter_report.json", {
        "profile": "standalone",
        "answer_input": "raw terminal assistant text",
        "reconstructed_answer": "stored separately and not passed to the strict parser",
        "evidence_rebuild_fail_reason": "removed from the scored fail_reason so a rebuild cannot change the parse",
        "not_done": [
            "pick the first Yes or No in prose",
            "repair duplicate JSON keys",
            "close a truncated answer",
            "scrape an earlier answer out of the transcript",
        ],
        "evaluator": "scripts/rsi/matching_evaluator.py",
        "evaluator_modified": False,
    })
    dump_json(directory / "03B_run_plan.json", run_plan(manifest))
    dump_json(directory / "worktree_preservation.json", preservation_report())
    dump_json(directory / "source_manifest.json", source_manifest())


def handoff_body(*, status: str, directory: Path, extra: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "step": "03A",
        "status": status,
        "host": socket.gethostname(),
        "started_from": {
            "specmaster_branch": "rsi/step-03a-baseline-harness",
            "specmaster_parent": BUILD_COMMIT,
            "open_agentrl_parent": OA_PARENT,
            "llama_factory_head": LF_HEAD,
        },
        "frozen_data": str(FROZEN_DIR),
        "logical_data_sha256": LOGICAL_DATA_SHA256,
        "artifact_dir": str(directory),
        "model_loaded": False,
        "predictor_called": False,
        "c0_executed": False,
        "improvement_candidate_executed": False,
        "gate_or_test_evaluated": False,
        "recorded_at": _now(),
        **dict(extra),
    }
