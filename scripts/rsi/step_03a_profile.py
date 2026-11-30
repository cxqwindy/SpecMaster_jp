"""Step 03A profile facts.

Importing this module does not import torch, a model, or a predictor.
Open-AgentRL is imported only when a caller asks for the prompt objects.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

OA_ROOT = Path("/fs_mol/cxq/Xmaster_AgentRL/Open-AgentRL")
LF_ROOT = Path("/fs_mol/cxq/Xmaster_AgentRL/repair_sft/LLaMA-Factory")
REPO = Path(__file__).resolve().parents[2]

A0_PROFILE = "a0_v61_four_tool"
FROZEN_DIR = REPO / "rsi_runs" / "step_02b3_20261126T230922+0800"
LOGICAL_DATA_SHA256 = "8b541261d30933cddad1a06ef78d3855df648b37cfca97f90c708c0622897be1"
BUILD_COMMIT = "d297e8be0eaa4254d76e8937bb4318936f95d7a8"
OA_PARENT = "8285ddfdabd210815086c577600b7fe038dcb6bd"
LF_HEAD = "cabe59a343c89e343dd731798ea21f6fdf9989ca"

A0_ROOT = LF_ROOT / "saves" / "qwen3-32b-nmr-matching-tool" / "full-v6_1"
A0_CHECKPOINT = A0_ROOT / "checkpoint-61"
A0_TRAINING_YAML = LF_ROOT / "examples" / "train_full" / "qwen3_32b_nmr_matching_tool_v6_1.yaml"
A0_TRAINING_JSON = LF_ROOT / "data" / "nmr_matching_tool_sft_v6_1.json"
A0_VAL_JSON = LF_ROOT / "data" / "nmr_matching_tool_sft_v6_1_val.json"
PREDICTION_CACHE = OA_ROOT / "recipe" / "nmr_matching_agent" / "prediction_cache.json"
TOOL_SOURCE = OA_ROOT / "verl" / "tools" / "nmr_matching_tools.py"

HISTORICAL_SYSTEM_SHA256 = "37b96c515b55c34b2ed8671816147ca3689fc43d661c1dfdb996348d3aeb5d2e"
HISTORICAL_TOOLS_SHA256 = "480147163acd5217b9dd3924c181eea771b07e8a87e10b13bd452605ba9337d2"
HISTORICAL_TRAINING_FILE_SHA256 = "e505d29847a7eaec9cf3447f076ce8100340c4c8faf1e9f39315616dd12c33e5"

TOOL_NAMES = (
    "count_atoms",
    "spectral_match",
    "check_substructure",
    "functional_group_scan",
)
PRODUCTION_TOOL_NAMES = TOOL_NAMES + ("peak_assignment",)

GENERATION = {
    "max_turns": 6,
    "max_new_tokens": 1024,
    "do_sample": False,
    "repetition_penalty": 1.05,
    "sampling_status": "code_default_not_proven_to_be_historical_eval",
    "turn_accounting": (
        "max_turns counts assistant generations. A tool call uses one turn and does not "
        "end the episode. The final answer, when it is produced, uses one of those turns. "
        "The prepared entry does not raise this budget."
    ),
}

ROUTER_ENABLED = False
WEIGHT_FILES = (
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "model.safetensors.index.json",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "training_args.bin",
)
COMPARED_SMALL_FILES = (
    "model.safetensors.index.json",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "training_args.bin",
)


def sha256_bytes(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_prompt_module():
    if str(OA_ROOT) not in sys.path:
        sys.path.insert(0, str(OA_ROOT))
    from recipe.nmr_matching_agent import prompt

    return prompt


def prompt_diff() -> dict[str, Any]:
    """Compare the verified v6.1 system text with the current five-tool prompt."""
    prompt = load_prompt_module()
    historical = prompt.A0_V61_SYSTEM_PROMPT
    current = prompt.build_system_prompt()
    historical_sha = sha256_bytes(historical)
    return {
        "historical_system_status": "verified" if historical_sha == HISTORICAL_SYSTEM_SHA256 else "unresolved",
        "historical_system_sha256": historical_sha,
        "historical_system_chars": len(historical),
        "current_five_tool_system_sha256": sha256_bytes(current),
        "texts_equal": historical == current,
        "historical_tool_names": list(prompt.A0_TOOL_NAMES),
        "current_default_tool_names": list(PRODUCTION_TOOL_NAMES),
        "historical_tools_wrapper_status": "inferred",
        "historical_tools_inner_status": "verified",
        "rendered_chat_template_status": "not_proven_identical",
        "reason": (
            "The v6.1 training file has one system string and one four-tool schema. "
            "That text does not document peak_assignment, the 0.90 similarity rule, or the "
            "later citation and strongest-negative rules. The current production prompt and "
            "TOOL_SCHEMAS do. The A0 profile shows the historical four-tool text and schemas. "
            "The production five-tool default is unchanged. This step does not tune the prompt, "
            "thresholds, tool methods, stopping policy, or weights. The Hugging Face rendering "
            "of those schemas is not proven byte-identical to the LLaMA-Factory qwen ToolFormatter."
        ),
    }


def effective_profile() -> dict[str, Any]:
    diff = prompt_diff()
    return {
        "profile": A0_PROFILE,
        "role": "prepared_c0_path",
        "c0_definition": "A0 four-tool agent with autonomous tool calls and Router OFF. Not a tool-free LLM.",
        "router_enabled": ROUTER_ENABLED,
        "tool_names": list(TOOL_NAMES),
        "production_default_unchanged": True,
        "system_prompt_sha256": diff["historical_system_sha256"],
        "system_prompt_status": diff["historical_system_status"],
        "tool_schema_status": "inner objects verified against the v6.1 training file; OpenAI wrapper inferred",
        "generation": GENERATION,
        "checkpoint_generation_config_disagrees_with_code_default": True,
        "prepared_sampling": "standalone code defaults, not the checkpoint generation_config.json",
        "accuracy_claim": None,
        "prompt_diff": diff,
    }
