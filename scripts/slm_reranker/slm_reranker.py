import yaml, time, random, argparse, json, traceback, re, sys
from collections import defaultdict
from requests.exceptions import ReadTimeout, ConnectionError, SSLError, ChunkedEncodingError
from huggingface_hub.utils import HfHubHTTPError
from datetime import datetime
from pathlib import Path
from agents import create_specialist_agents, create_orchestrator_agent
from agent_wrappers import create_agent_wrappers
from models import load_models
from tools import (
    clear_current_item_id_mapping,
    dispatcher,
    merger,
    retrieve_item_metadata_for_category,
    retrieve_item_metadata_for_heuristic,
    retrieve_user_profile,
    set_current_item_id_mapping,
)
from utils import (
    build_local_item_id_maps,
    classify_ranked_items_policy_errors,
    classify_ranked_items_validation_errors,
    format_duration,
    extract_partial_lists_from_text,
    extract_ranked_items_from_text,
    extract_items_for_sampled_users,
    map_item_ids,
    summarize_ranked_items_policy_counts,
    validate_ranked_items_allow_missing,
)

try:
    from openai import APITimeoutError as OpenAIAPITimeoutError
    from openai import APIConnectionError as OpenAIAPIConnectionError
    from openai import APIStatusError as OpenAIAPIStatusError
    OPENAI_TRANSIENT_EXCEPTIONS = (
        OpenAIAPITimeoutError,
        OpenAIAPIConnectionError,
        OpenAIAPIStatusError,
    )
    OPENAI_TIMEOUT_EXCEPTIONS = (OpenAIAPITimeoutError,)
    OPENAI_NETWORK_EXCEPTIONS = (OpenAIAPIConnectionError,)
except Exception:
    OPENAI_TRANSIENT_EXCEPTIONS = ()
    OPENAI_TIMEOUT_EXCEPTIONS = ()
    OPENAI_NETWORK_EXCEPTIONS = ()

TRANSIENT_REQUEST_EXCEPTIONS = (
    ReadTimeout,
    TimeoutError,
    ConnectionError,
    SSLError,
    ChunkedEncodingError,
    HfHubHTTPError,
    json.JSONDecodeError,
) + OPENAI_TRANSIENT_EXCEPTIONS


WORKING_DIR = Path(__file__).resolve().parent  # slm_reranker
ROOT_DIR = WORKING_DIR.parent.parent           # SLMRERANKER
RESOURCES_PATH = ROOT_DIR / "resources"
CONFIG_PATH = RESOURCES_PATH / "config.yaml"

ENABLE_SPECIALIST_VALIDATION_RETRIES = False
ENABLE_ORCHESTRATOR_RESPONSE_RETRIES = False
ENABLE_USER_RETRIES = False
ENABLE_INPUT_FALLBACK = False
ORCHESTRATOR_MAX_REQUEST_RETRIES = 7
TRANSIENT_RETRY_BACKOFF_BASE_S = 5
TRANSIENT_RETRY_BACKOFF_CAP_S = 60
DEFAULT_PROMPTS_FILE = "prompts_v3.yaml"
OUTPUT_VARIANTS = ("diversity", "accuracy")
MERGE_TOOL_NAME = "merger"
HEURISTIC_WRAPPER_BY_VARIANT = {
    "diversity": "diversity_agent_wrapper",
    "accuracy": "accuracy_agent_wrapper",
}
FINAL_OUTPUT_KEY_BY_VARIANT = {
    "diversity": "diversity_ranked_items",
    "accuracy": "accuracy_ranked_items",
}


def _slugify_filename_component(value, *, max_len: int | None = None) -> str:
    """Convert arbitrary text to a compact, filename-safe lowercase slug."""
    compact = re.sub(r"[^a-z0-9]+", "-", str(value).strip().lower()).strip("-")
    compact = re.sub(r"-{2,}", "-", compact)
    if not compact:
        compact = "na"
    if max_len is not None and len(compact) > max_len:
        compact = compact[:max_len].rstrip("-") or compact[:max_len]
    return compact


def _build_model_family_slug(model_name) -> str:
    """Reduce a model id/repo id to a compact family/version slug for filenames."""
    tail = str(model_name).strip().split("/")[-1]
    tail = re.sub(r"(?i)-instruct\b", "", tail)
    tail = tail.replace(":", "-")
    return _slugify_filename_component(tail, max_len=48)


def _build_model_config_slug(config: dict) -> str:
    """Build a compact backend+LLM+SLM slug for output/error filenames."""
    models_cfg = config.get("models") or {}
    backend = str(models_cfg.get("backend", "unknown")).strip()
    backend_slug = {
        "huggingface_remote": "hfr",
        "vllm": "vllm",
    }.get(backend, _slugify_filename_component(backend, max_len=12))

    if backend == "huggingface_remote":
        backend_cfg = models_cfg.get("huggingface") or {}
        llm_cfg = backend_cfg.get("llm") or {}
        slm_cfg = backend_cfg.get("slm") or {}

        def _hf_model_slug(role: str, model_cfg: dict) -> str:
            family_slug = _build_model_family_slug(model_cfg.get("model", "na"))
            max_new_tokens = model_cfg.get("max_new_tokens", "na")
            return f"{role}-{family_slug}-out{max_new_tokens}"

        return f"{backend_slug}_{_hf_model_slug('llm', llm_cfg)}_{_hf_model_slug('slm', slm_cfg)}"

    if backend == "vllm":
        backend_cfg = models_cfg.get("vllm") or {}
        llm_cfg = backend_cfg.get("llm") or {}
        slm_cfg = backend_cfg.get("slm") or {}

        def _vllm_model_slug(role: str, model_cfg: dict) -> str:
            family_slug = _build_model_family_slug(model_cfg.get("model", "na"))
            max_tokens = model_cfg.get("max_tokens", "na")
            return f"{role}-{family_slug}-out{max_tokens}"

        return f"{backend_slug}_{_vllm_model_slug('llm', llm_cfg)}_{_vllm_model_slug('slm', slm_cfg)}"

    if backend == "hybrid":
        hybrid_cfg = models_cfg.get("hybrid") or {}
        llm_cfg = hybrid_cfg.get("llm") or {}
        slm_cfg = hybrid_cfg.get("slm") or {}

        def _hf_model_slug(role: str, model_cfg: dict) -> str:
            family_slug = _build_model_family_slug(model_cfg.get("model", "na"))
            max_new_tokens = model_cfg.get("max_new_tokens", "na")
            return f"{role}-{family_slug}-out{max_new_tokens}"

        def _vllm_model_slug(role: str, model_cfg: dict) -> str:
            family_slug = _build_model_family_slug(model_cfg.get("model", "na"))
            max_tokens = model_cfg.get("max_tokens", "na")
            return f"{role}-{family_slug}-out{max_tokens}"

        return (
            f"hyb_"
            f"{_hf_model_slug('llm', llm_cfg)}_"
            f"{_vllm_model_slug('slm', slm_cfg)}"
        )

    return backend_slug


def _build_final_artifact_paths(
    run_output_stem: str,
    *,
    output_dir: Path,
    error_dir: Path,
    log_dir: Path,
    timestamp: str,
    collision_suffix: str = "",
) -> tuple[dict[str, Path], Path, Path]:
    """Build the finalized timestamped artifact paths for one run."""
    timestamp_token = f"{timestamp}{collision_suffix}"
    output_paths = {
        variant: output_dir / f"{run_output_stem}_{variant}_{timestamp_token}.tsv"
        for variant in OUTPUT_VARIANTS
    }
    error_path = error_dir / f"{run_output_stem}_error_counts_{timestamp_token}.tsv"
    log_path = log_dir / f"{run_output_stem}_{timestamp_token}.log"
    return output_paths, error_path, log_path


def _select_available_final_artifact_paths(
    run_output_stem: str,
    *,
    output_dir: Path,
    error_dir: Path,
    log_dir: Path,
    timestamp: str,
) -> tuple[dict[str, Path], Path, Path]:
    """Reserve a collision-free set of finalized artifact paths sharing one timestamp token."""
    collision_index = 0
    while True:
        collision_suffix = "" if collision_index == 0 else f"_{collision_index}"
        output_paths, error_path, log_path = _build_final_artifact_paths(
            run_output_stem,
            output_dir=output_dir,
            error_dir=error_dir,
            log_dir=log_dir,
            timestamp=timestamp,
            collision_suffix=collision_suffix,
        )
        candidate_paths = [*output_paths.values(), error_path, log_path]
        if not any(path.exists() for path in candidate_paths):
            return output_paths, error_path, log_path
        collision_index += 1


def _redirect_run_output_to_log(log_path: Path) -> object:
    """Redirect stdout and stderr to the given log file path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_stream = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = log_stream
    sys.stderr = log_stream
    return log_stream


def _get_message_role(message) -> str | None:
    """Best-effort role extraction for LangChain message objects and dicts."""
    if isinstance(message, dict):
        return message.get("role")

    role = getattr(message, "role", None)
    if role:
        return role

    message_type = getattr(message, "type", None)
    if message_type == "ai":
        return "assistant"
    if message_type == "tool":
        return "tool"

    class_name = type(message).__name__
    if class_name in {"AIMessage", "AIMessageChunk"}:
        return "assistant"
    if class_name in {"ToolMessage", "ToolMessageChunk"}:
        return "tool"

    return None


def _get_message_name(message) -> str | None:
    """Best-effort tool/message name extraction for LangChain message objects and dicts."""
    if isinstance(message, dict):
        return message.get("name")

    return getattr(message, "name", None)


def _get_message_tool_call_id(message) -> str | None:
    """Best-effort tool-call/message id extraction for tool messages."""
    if isinstance(message, dict):
        value = message.get("tool_call_id") or message.get("id")
    else:
        value = getattr(message, "tool_call_id", None) or getattr(message, "id", None)

    if value is None:
        return None

    normalized = str(value).strip()
    return normalized or None


def _build_tool_message_key(name: str | None, tool_call_id: str | None, content) -> str:
    """Build a dedup key for tool messages that is stable across stream updates."""
    normalized_name = str(name).strip() if name is not None else ""
    normalized_tool_call_id = str(tool_call_id).strip() if tool_call_id is not None else ""

    if normalized_name and normalized_tool_call_id:
        return f"{normalized_name}:{normalized_tool_call_id}"

    if normalized_name:
        return f"{normalized_name}:{_sanitize_log_value(content, max_len=300)}"

    if normalized_tool_call_id:
        return normalized_tool_call_id

    return _sanitize_log_value(content, max_len=300)


def _contains_unexecuted_tool_call_syntax(text: str) -> bool:
    """Detect assistant text that still looks like a textual tool call, not a final answer."""
    if not text:
        return False

    stripped = text.strip()
    if "<tool_call>" in stripped or "</tool_call>" in stripped:
        return True
    if re.search(r'"name"\s*:\s*"(merger|merger_diversity|merger_accuracy)"', stripped) and re.search(r'"arguments"\s*:', stripped):
        return True
    return False


def _sanitize_log_value(value, max_len: int = 240) -> str:
    """Collapse whitespace and cap long values for single-line structured logs."""
    if value is None:
        return ""
    compact = re.sub(r"\s+", " ", str(value)).strip()
    if len(compact) > max_len:
        return compact[: max_len - 3] + "..."
    return compact


def _classify_endpoint_error_label(error) -> str | None:
    """Return a stable endpoint-family label for transient remote/provider errors."""
    status = getattr(error, "response", None)
    status_code = getattr(status, "status_code", None)
    if status_code is None:
        status_code = getattr(error, "status_code", None)

    if isinstance(error, (ReadTimeout, TimeoutError) + OPENAI_TIMEOUT_EXCEPTIONS):
        return "timeout"
    if isinstance(error, (ConnectionError, SSLError, ChunkedEncodingError) + OPENAI_NETWORK_EXCEPTIONS):
        return "network"
    if status_code is not None and 500 <= status_code < 600:
        return "server_5xx"
    if isinstance(error, json.JSONDecodeError):
        return "provider_json_decode"
    return None


def _extract_error_payload(text: str):
    """Parse machine-readable wrapper error payloads from tool content."""
    if not isinstance(text, str) or not text.strip():
        return None

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None

    error_payload = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error_payload, dict):
        return None

    return {
        "type": _sanitize_log_value(error_payload.get("type", "unknown_error"), max_len=80),
        "message": _sanitize_log_value(error_payload.get("message", ""), max_len=400),
        "labels": [
            _sanitize_log_value(label, max_len=80)
            for label in error_payload.get("labels", [])
            if _sanitize_log_value(label, max_len=80)
        ] if isinstance(error_payload.get("labels"), list) else [],
    }


def _normalize_tool_call_name_and_args(tool_call):
    """Best-effort normalization for LangChain/OpenAI-style tool call payloads."""
    if isinstance(tool_call, dict):
        name = tool_call.get("name")
        args = tool_call.get("args")
        if name is None and isinstance(tool_call.get("function"), dict):
            name = tool_call["function"].get("name")
            args = tool_call["function"].get("arguments", args)
    else:
        name = getattr(tool_call, "name", None)
        args = getattr(tool_call, "args", None)

    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass

    return name, args


def _normalize_recommendation_list(recommendation_list) -> list[str]:
    """Normalize a recommendation payload to a clean ordered list of item IDs."""
    if recommendation_list is None:
        return []

    if isinstance(recommendation_list, str):
        raw_items = recommendation_list.split(",")
    elif isinstance(recommendation_list, (list, tuple)):
        raw_items = recommendation_list
    else:
        raw_items = [recommendation_list]

    return [str(item_id).strip() for item_id in raw_items if str(item_id).strip()]


def _dispatch_keys_to_wrapper_names(dispatcher_output: dict, wrapper_tool_names: set[str]) -> set[str]:
    """Map non-empty dispatcher keys to the corresponding specialist wrapper names."""
    required_wrappers = set()

    if not isinstance(dispatcher_output, dict):
        return required_wrappers

    for key, value in dispatcher_output.items():
        if not isinstance(key, str) or not isinstance(value, list) or not value:
            continue
        wrapper_name = f"{key.strip()}_agent_wrapper"
        if wrapper_name in wrapper_tool_names:
            required_wrappers.add(wrapper_name)

    return required_wrappers


def _wrapper_name_to_dispatcher_key(wrapper_name: str) -> str | None:
    """Map a specialist wrapper tool name back to its dispatcher key."""
    if not isinstance(wrapper_name, str):
        return None
    suffix = "_agent_wrapper"
    if not wrapper_name.endswith(suffix):
        return None
    key = wrapper_name[: -len(suffix)].strip()
    return key or None


def _normalize_tool_item_list(items) -> list[str] | None:
    """Normalize a tool payload item list into clean string IDs."""
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except json.JSONDecodeError:
            return None

    if not isinstance(items, list):
        return None

    normalized_items = []
    for item in items:
        normalized_item = str(item).strip()
        if not normalized_item:
            return None
        normalized_items.append(normalized_item)
    return normalized_items


def _extract_and_validate_variant_outputs(
    text: str,
    *,
    expected_items: list[str],
    expected_len: int,
) -> tuple[dict | None, dict[str, list[str]], dict[str, bool]]:
    """Parse a dual-output payload and validate each variant with missing items allowed."""
    payload = extract_partial_lists_from_text(text)
    ranked_items_by_variant = {variant: [] for variant in OUTPUT_VARIANTS}
    valid_by_variant = {variant: False for variant in OUTPUT_VARIANTS}

    if payload is None:
        return None, ranked_items_by_variant, valid_by_variant

    for variant in OUTPUT_VARIANTS:
        output_key = FINAL_OUTPUT_KEY_BY_VARIANT[variant]
        candidate_ranked_items = payload.get(output_key, []) if isinstance(payload.get(output_key), list) else []
        valid_by_variant[variant], _ = validate_ranked_items_allow_missing(
            expected_items,
            candidate_ranked_items,
            expected_len,
            allow_empty=False,
        )
        ranked_items_by_variant[variant] = candidate_ranked_items

    return payload, ranked_items_by_variant, valid_by_variant


def _build_merger_recovery_inputs(
    *,
    recommendation_list: list[str],
    wrapper_success_outputs: dict[str, list[str]],
) -> dict:
    """Build deterministic merger inputs from specialist outputs that actually exist."""
    heuristic_wrapper_names = set(HEURISTIC_WRAPPER_BY_VARIANT.values())
    category_partial_lists = {}
    for wrapper_name in sorted(set(wrapper_success_outputs.keys()) - heuristic_wrapper_names):
        if wrapper_name not in wrapper_success_outputs:
            continue
        category_partial_lists[wrapper_name] = list(wrapper_success_outputs[wrapper_name])

    return {
        "recommendation_list": list(recommendation_list),
        "category_partial_lists": category_partial_lists,
        "diversity_ranked_items": (
            list(wrapper_success_outputs[HEURISTIC_WRAPPER_BY_VARIANT["diversity"]])
            if HEURISTIC_WRAPPER_BY_VARIANT["diversity"] in wrapper_success_outputs
            else None
        ),
        "accuracy_ranked_items": (
            list(wrapper_success_outputs[HEURISTIC_WRAPPER_BY_VARIANT["accuracy"]])
            if HEURISTIC_WRAPPER_BY_VARIANT["accuracy"] in wrapper_success_outputs
            else None
        ),
    }


def _normalize_wrapper_request_args(tool_args) -> dict | None:
    """Normalize wrapper tool-call arguments to {user_id, items}."""
    if not isinstance(tool_args, dict):
        return None

    user_id = tool_args.get("user_id")
    items = _normalize_tool_item_list(tool_args.get("items"))
    if user_id is None or items is None:
        return None

    normalized_user_id = str(user_id).strip()
    if not normalized_user_id:
        return None

    return {"user_id": normalized_user_id, "items": items}


def _normalize_partial_lists_payload(partial_lists) -> dict[str, list[str]] | None:
    """Normalize merger partial_lists payloads for exact comparison."""
    if not isinstance(partial_lists, dict):
        return None

    normalized = {}
    for key, value in partial_lists.items():
        normalized_key = str(key).strip()
        normalized_items = _normalize_tool_item_list(value)
        if not normalized_key or normalized_items is None:
            return None
        normalized[normalized_key] = normalized_items

    return normalized


def _normalize_merger_category_partial_lists_payload(
    partial_lists,
    *,
    category_wrapper_names: set[str],
) -> tuple[dict[str, list[str]] | None, dict[str, str]]:
    """
    Normalize merger category_partial_lists using strict known category aliases only.

    Safe normalization rules:
    - keep canonical wrapper names as-is
    - map only exact known dispatcher/category keys to their wrapper names
    - leave unknown keys untouched so they still surface as unexpected later
    - reject collisions, e.g. both `electronics` and `electronics_agent_wrapper`
    """
    if not isinstance(partial_lists, dict):
        return None, {}

    alias_to_wrapper = {}
    for wrapper_name in category_wrapper_names:
        dispatcher_key = _wrapper_name_to_dispatcher_key(wrapper_name)
        if dispatcher_key:
            alias_to_wrapper[dispatcher_key] = wrapper_name

    normalized = {}
    normalized_key_sources = {}

    for key, value in partial_lists.items():
        raw_key = str(key).strip()
        normalized_items = _normalize_tool_item_list(value)
        if not raw_key or normalized_items is None:
            return None, {}

        canonical_key = alias_to_wrapper.get(raw_key, raw_key)
        existing_source = normalized_key_sources.get(canonical_key)
        if existing_source is not None and existing_source != raw_key:
            return None, {}

        normalized[canonical_key] = normalized_items
        normalized_key_sources[canonical_key] = raw_key

    normalized_aliases = {
        original_key: canonical_key
        for canonical_key, original_key in normalized_key_sources.items()
        if original_key != canonical_key
    }
    return normalized, normalized_aliases


def _record_error_count(
    error_counts: dict[tuple[str, str, str, str, str], int],
    *,
    user: str,
    entity_name: str,
    error_family: str,
    error_label: str,
    related_entity: str | None = None,
    amount: int = 1,
) -> None:
    """Increment an aggregated error counter keyed by user/entity/family/label/related_entity."""
    if amount <= 0:
        return
    normalized_user = str(user).strip() or "-"
    normalized_entity_name = str(entity_name).strip() or "-"
    normalized_error_family = str(error_family).strip() or "unknown_family"
    normalized_error_label = str(error_label).strip() or "unknown_error"
    normalized_related_entity = str(related_entity).strip() if related_entity is not None else "-"
    normalized_related_entity = normalized_related_entity or "-"
    error_counts[
        (
            normalized_user,
            normalized_entity_name,
            normalized_error_family,
            normalized_error_label,
            normalized_related_entity,
        )
    ] += amount


def _record_error_labels(
    error_counts: dict[tuple[str, str, str, str, str], int],
    *,
    user: str,
    entity_name: str,
    error_family: str,
    labels: list[str],
    related_entity: str | None = None,
) -> None:
    """Record all labels for a user/entity/family pair."""
    for label in labels:
        _record_error_count(
            error_counts,
            user=user,
            entity_name=entity_name,
            error_family=error_family,
            error_label=label,
            related_entity=related_entity,
        )


def _record_error_count_map(
    error_counts: dict[tuple[str, str, str, str, str], int],
    *,
    user: str,
    entity_name: str,
    error_family: str,
    counts: dict[str, int],
    related_entity: str | None = None,
) -> None:
    """Record a quantitative count map for one user/entity/family."""
    for label, amount in counts.items():
        _record_error_count(
            error_counts,
            user=user,
            entity_name=entity_name,
            error_family=error_family,
            error_label=label,
            related_entity=related_entity,
            amount=amount,
        )


def _write_error_counts_snapshot(
    error_counts: dict[tuple[str, str, str, str, str], int],
    output_path: Path,
) -> None:
    """Persist the aggregated error-count snapshot to disk."""
    with open(output_path, "w", encoding="utf-8", newline="") as error_f:
        error_f.write("user_id\tentity_name\terror_family\terror_label\trelated_entity\tcount\n")
        for (user_id, entity_name, error_family, error_label, related_entity), count in sorted(error_counts.items()):
            error_f.write(
                f"{user_id}\t{entity_name}\t{error_family}\t{error_label}\t{related_entity}\t{count}\n"
            )


def _labels_from_orchestrator_state(
    *,
    dispatcher_execution_count: int,
    attempt_dispatcher_output_valid: bool,
    missing_required_wrappers: list[str],
    required_wrapper_failures: list[str],
    invalid_wrapper_args: list[str],
    wrong_wrapper_user_ids: list[str],
    wrong_wrapper_items: list[str],
    unexpected_successful_wrappers: list[str],
    duplicated_successful_wrappers: list[str],
    unexpected_partial_list_wrappers: list[str],
    omitted_successful_wrappers: list[str],
    merger_partial_list_switches: list[str],
    merger_execution_count: int,
    attempt_merger_partial_lists,
    merger_recommendation_list_matches: bool,
    merger_tool_ranked_items: list[str],
    merger_output_valid: bool,
    assistant_expected_items: list[str],
    assistant_expected_len: int,
    assistant_tool_call_syntax_leftover: bool,
    assistant_valid: bool,
    assistant_ranked_items: list[str],
    merger_assistant_mismatch: bool,
) -> list[str]:
    """Map orchestrator/tool contract state to stable error labels."""
    labels = []

    if dispatcher_execution_count == 0:
        labels.append("dispatcher_not_called")
    elif dispatcher_execution_count != 1:
        labels.append("dispatcher_called_multiple_times")
    elif not attempt_dispatcher_output_valid:
        labels.append("dispatcher_output_invalid")

    if missing_required_wrappers:
        labels.append("required_wrapper_not_called")
    if required_wrapper_failures:
        labels.append("required_wrapper_failed")
    if invalid_wrapper_args:
        labels.append("wrapper_call_args_invalid")
    if wrong_wrapper_user_ids:
        labels.append("wrapper_wrong_user_id")
    if wrong_wrapper_items:
        labels.append("wrapper_wrong_items")
    if unexpected_successful_wrappers:
        labels.append("unexpected_wrapper_success")
    if duplicated_successful_wrappers:
        labels.append("wrapper_duplicate_success")
    if unexpected_partial_list_wrappers:
        labels.append("partial_lists_unexpected_wrapper")
    if omitted_successful_wrappers:
        labels.append("partial_lists_omitted_wrapper")
    if merger_partial_list_switches:
        labels.append("merger_wrong_list")

    if merger_execution_count == 0:
        labels.append("merger_not_called")
    elif merger_execution_count != 1:
        labels.append("merger_called_multiple_times")
    elif attempt_merger_partial_lists is None:
        labels.append("merger_partial_lists_invalid")
    elif not merger_recommendation_list_matches:
        labels.append("merger_wrong_recommendation_list")
    elif not merger_tool_ranked_items or not merger_output_valid:
        labels.append("merger_output_invalid")

    if assistant_tool_call_syntax_leftover:
        labels.append("assistant_unexecuted_tool_call")
    elif not assistant_ranked_items:
        labels.append("assistant_output_invalid")
    elif not assistant_valid:
        labels.extend(
            classify_ranked_items_validation_errors(
                assistant_expected_items,
                assistant_ranked_items,
                assistant_expected_len,
            )
            or ["assistant_output_invalid"]
        )

    if merger_assistant_mismatch:
        labels.append("assistant_merger_mismatch")

    # Preserve insertion order while deduplicating.
    return list(dict.fromkeys(labels))


def _print_user_summary(
    *,
    user: str,
    recommendation_list: list[str],
    output_source: str,
    merge_tools_executed_for_output: set[str],
    merge_tools_used_directly: set[str],
    response_attempts_used: int,
    total_orchestrator_request_retries: int,
    user_attempts_used: int,
    final_wrapper_called_tools: set[str],
    final_wrapper_success_tools: set[str],
    final_wrapper_error_details: dict,
    final_partial_list_keys: dict[str, set[str]],
    output_items_counts: dict[str, int],
) -> None:
    """Emit a complete per-user summary block."""
    final_partial_key_union = set().union(*final_partial_list_keys.values()) if final_partial_list_keys else set()
    final_omitted_wrappers = sorted(final_wrapper_success_tools - final_partial_key_union)
    merge_tools_executed = ", ".join(sorted(merge_tools_executed_for_output)) if merge_tools_executed_for_output else "-"
    merge_tools_direct = ", ".join(sorted(merge_tools_used_directly)) if merge_tools_used_directly else "-"

    print(
        f"🧠 [ORCHESTRATOR] USER_OUTPUT_SOURCE user={user} source={output_source} "
        f"merge_tools_executed=\"{merge_tools_executed}\" "
        f"merge_tools_used_directly=\"{merge_tools_direct}\""
    )
    print(
        f"📊 [ORCHESTRATOR] USER_SUMMARY user={user} "
        f"input_items={len(recommendation_list)} "
        f"output_source={output_source} "
        f"merge_tools_executed=\"{merge_tools_executed}\" "
        f"merge_tools_used_directly=\"{merge_tools_direct}\" "
        f"user_attempts_used={user_attempts_used} "
        f"response_attempts_used={response_attempts_used} "
        f"orchestrator_request_retries={total_orchestrator_request_retries} "
        f"wrappers_called={len(final_wrapper_called_tools)} "
        f"wrappers_succeeded={len(final_wrapper_success_tools)} "
        f"wrappers_failed={len(final_wrapper_error_details)} "
        f"wrappers_omitted={len(final_omitted_wrappers)} "
        f"diversity_output_items={output_items_counts.get('diversity', 0)} "
        f"accuracy_output_items={output_items_counts.get('accuracy', 0)}"
    )
    print(
        f"🧠 [ORCHESTRATOR] USER_WRAPPERS_CALLED user={user} "
        f"wrappers=\"{', '.join(sorted(final_wrapper_called_tools)) if final_wrapper_called_tools else '-'}\""
    )
    print(
        f"🧠 [ORCHESTRATOR] USER_WRAPPERS_SUCCEEDED user={user} "
        f"wrappers=\"{', '.join(sorted(final_wrapper_success_tools)) if final_wrapper_success_tools else '-'}\""
    )
    if final_wrapper_error_details:
        failure_summary = "; ".join(
            f"{wrapper}:{details['type']}"
            for wrapper, details in sorted(final_wrapper_error_details.items())
        )
        print(f"❌ [ORCHESTRATOR] USER_WRAPPER_FAILURES user={user} details=\"{_sanitize_log_value(failure_summary, max_len=500)}\"")
    if final_omitted_wrappers:
        print(
            f"⚠️ [ORCHESTRATOR] USER_WRAPPER_OMISSIONS user={user} "
            f"wrappers=\"{', '.join(final_omitted_wrappers)}\""
        )


def main():
    """
    Main script to run the multi-agent reranking pipeline.

    This script performs the following steps:

    1. Loads configuration and recommendations data from YAML/TSV files.
    2. Loads a user list file and extracts up to N input items per user from
    recommendations.
    3. Loads prompt templates, categories, and heuristics.
    4. Creates specialist agents (category or heuristic) and wraps them as tools.
    5. Creates an orchestrator agent that coordinates the specialists.
    6. Dispatches user items to specialist agents and invokes one deterministic merger tool
       that returns both final output variants.
    7. Streams and prints the orchestrator's responses for each user, with
       capped transient request retries on endpoint/network/server errors.
    8. Writes per-user ranked items to two TSV files named:
       MALMR_{recommendation_method}_{users_file_stem}_{prompts_file_stem}_{model_slug}_diversity.tsv
       MALMR_{recommendation_method}_{users_file_stem}_{prompts_file_stem}_{model_slug}_accuracy.tsv
    9. Measures and prints execution time per user and overall.

    Output validation and fallback:
    - Final lists may omit items, but they must not contain duplicate IDs or items outside the input list.
    - The dispatcher -> specialists -> merger contract is mandatory.
    - Specialist wrappers do not retry request/validation failures; malformed outputs are normalized
      and then accepted as the specialist output for downstream use.
    - Full-user retries and orchestrator response retries are currently disabled.
    - If the merger step is missing or invalid, one deterministic merger recovery is attempted
      using the wrapper outputs already collected for that user; if that recovery fails, the user is skipped.

    Randomness and reproducibility:

    - A global seed (from `experimental_setup.seed` in config.yaml, default=42)
    is set for any downstream randomness.
    - Model generation is deterministic (`temperature=0`) so outputs are consistent.

    Execution:

    To run the script in background, use:

        METHOD=itemknn
        USERS_FILE=user_quartiles_sampled_q1.tsv
        PROMPTS_FILE=prompts_v3.yaml
        nohup python3 -u ./scripts/slm_reranker/slm_reranker.py \
          --recommendation-method "$METHOD" \
          --users-file "$USERS_FILE" \
          --prompts-file "$PROMPTS_FILE" &
    """

    start_time = time.time()

    parser = argparse.ArgumentParser(
        description="Run SLM reranker.",
        epilog=(
            "Example background run:\n"
            "  METHOD=itemknn\n" 
            "  USERS_FILE=user_quartiles_sampled_q1.tsv\n"
            f"  PROMPTS_FILE={DEFAULT_PROMPTS_FILE}\n"
            "  nohup python3 -u ./scripts/slm_reranker/slm_reranker.py "
            "--recommendation-method \"$METHOD\" --users-file \"$USERS_FILE\" --prompts-file \"$PROMPTS_FILE\" &"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--recommendation-method", type=str, required=True,
                        help="Recommendations method (itemknn|userknn).")
    parser.add_argument("--users-file", required=True,
                        help="User file name. Resolved relative to users_path in config.")
    parser.add_argument(
        "--prompts-file",
        default=DEFAULT_PROMPTS_FILE,
        help=f"Prompts file name in resources/ (default: {DEFAULT_PROMPTS_FILE}).",
    )
    args = parser.parse_args()

    ## Load recommendations
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        CONFIG = yaml.safe_load(f)
    
    DATA = CONFIG.get("data")
    if not DATA:
        raise KeyError("❌ Config missing data section")
    
    RECOMMENDATIONS = DATA.get("recommendations")
    if not RECOMMENDATIONS:
        raise KeyError("❌ Config missing recommendations section")
    
    recommendation_method_paths = {
        "itemknn": RECOMMENDATIONS.get("itemknn_path"),
        "userknn": RECOMMENDATIONS.get("userknn_path")
    }
    recommendation_method = args.recommendation_method

    if recommendation_method not in recommendation_method_paths:
        raise ValueError(f"❌ Invalid method '{recommendation_method}'. Use 'itemknn' or 'userknn'.")

    recommendations_path = ROOT_DIR / recommendation_method_paths[recommendation_method]

    ## Load experimental setup
    EXPERIMENTAL_SETUP = CONFIG.get("experimental_setup")
    
    OUTPUT_DIR = ROOT_DIR / "data" / "reranked"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ERROR_DIR = ROOT_DIR / "data" / "errors"
    ERROR_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR = ROOT_DIR / "log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    users_file_path = DATA.get("users_file_path")
    if not users_file_path:
        raise KeyError("❌ Config missing users_file_path")

    # Suffix output/error/log artifacts with users file stem, prompts file stem, and a compact model signature.
    user_file_stem = Path(args.users_file).stem
    prompts_file_stem = Path(args.prompts_file).stem
    model_config_slug = _build_model_config_slug(CONFIG)
    run_output_stem = f"MALMR_{recommendation_method}_{user_file_stem}_{prompts_file_stem}_{model_config_slug}"
    run_session_token = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUTPUT_TSV_PATHS = {
        variant: OUTPUT_DIR / f"{run_output_stem}_{variant}_{run_session_token}.tsv.tmp"
        for variant in OUTPUT_VARIANTS
    }
    ERROR_TSV_PATH = ERROR_DIR / f"{run_output_stem}_error_counts_{run_session_token}.tsv.tmp"
    LOG_PATH = LOG_DIR / f"{run_output_stem}_{run_session_token}.log.tmp"
    log_stream = _redirect_run_output_to_log(LOG_PATH)

    n_input_items = EXPERIMENTAL_SETUP.get("n_input_items", 20)

    output_items = EXPERIMENTAL_SETUP.get("n_output_items")
    if output_items is None:
        output_items = n_input_items

    SEED = EXPERIMENTAL_SETUP.get("seed", 42) 
    random.seed(SEED) 

    users_base_dir = ROOT_DIR / Path(users_file_path)
    sampled_data = []
    u_path = users_base_dir / args.users_file
    file_data = extract_items_for_sampled_users(
        recommendations_path,
        u_path,
        n_input_items,
    )
    sampled_data.extend(list(file_data.items()))
    print(f"🧠 [ORCHESTRATOR] USERS_LOADED file={args.users_file}")
    for variant, output_path in OUTPUT_TSV_PATHS.items():
        print(f"🧠 [ORCHESTRATOR] TEMP_OUTPUT_TSV path={output_path} variant={variant}")
    print(f"🧠 [ORCHESTRATOR] TEMP_ERROR_TSV path={ERROR_TSV_PATH}")
    print(f"🧠 [ORCHESTRATOR] TEMP_LOG_FILE path={LOG_PATH}")


    ## Load prompts
    prompts_path = RESOURCES_PATH / args.prompts_file
    with open(prompts_path, "r") as f:
        prompts = yaml.safe_load(f)
    print(f"🧠 [ORCHESTRATOR] PROMPTS_LOADED path={prompts_path}")

    category_agent_prompt_template = prompts["category_agent_prompt_template"]
    if not category_agent_prompt_template:
        raise KeyError("❌ Missing category_agent_prompt_template in prompts.yaml")
    
    heuristic_agent_prompt_template = prompts["heuristic_agent_prompt_template"]
    if not heuristic_agent_prompt_template:
        raise KeyError("❌ Missing heuristic_agent_prompt_template in prompts.yaml")
    
    orchestrator_agent_prompt_template = prompts["orchestrator_agent_prompt"]
    if not orchestrator_agent_prompt_template:
        raise KeyError("❌ Missing orchestrator_agent_prompt in prompts.yaml") 
    
    query_template = prompts["query_template"]
    if not query_template:
        raise KeyError("❌ Missing query_template in prompts.yaml") 

    
    ## Load categories and heuristics
    categories = CONFIG.get("categories", [])
    heuristics = CONFIG.get("heuristics", [])
    if set(heuristics) != set(OUTPUT_VARIANTS):
        raise ValueError(
            f"❌ Heuristics configuration must be exactly {list(OUTPUT_VARIANTS)} for the dual-output pipeline. "
            f"Found: {heuristics}"
        )
    print(f"🧠 [ORCHESTRATOR] CATEGORIES_LOADED values={categories}")
    print(f"🧠 [ORCHESTRATOR] HEURISTICS_LOADED values={heuristics}")


    ## Specialist agents params
    agent_specs = {c: "category" for c in categories}
    agent_specs.update({h: "heuristic" for h in heuristics})

    ## Load models once per run and reuse the model clients across users.
    llm, slm = load_models(config=CONFIG)
    orchestrator_model = llm
    specialist_model_by_type = {
        "category": slm,
        "heuristic": slm,
    }

    prompt_templates = {
        "category": category_agent_prompt_template,
        "heuristic": heuristic_agent_prompt_template
    }

    tool_map = {
        "category": [retrieve_item_metadata_for_category, retrieve_user_profile],
        "heuristic": [retrieve_item_metadata_for_heuristic, retrieve_user_profile],
    }

    orchestrator_tools = [dispatcher, merger]

    error_counts: dict[tuple[str, str, str, str, str], int] = defaultdict(int)

    def persist_error_counts() -> None:
        """Persist the current aggregated error-count snapshot."""
        _write_error_counts_snapshot(error_counts, ERROR_TSV_PATH)

    def record_error_count(
        *,
        user: str,
        entity_name: str,
        error_family: str,
        error_label: str,
        related_entity: str | None = None,
        amount: int = 1,
    ) -> None:
        """Record one aggregated error increment and persist it immediately."""
        _record_error_count(
            error_counts,
            user=user,
            entity_name=entity_name,
            error_family=error_family,
            error_label=error_label,
            related_entity=related_entity,
            amount=amount,
        )
        persist_error_counts()

    def record_error_labels(
        *,
        user: str,
        entity_name: str,
        error_family: str,
        labels: list[str],
        related_entity: str | None = None,
    ) -> None:
        """Record multiple aggregated error-label increments and persist them immediately."""
        _record_error_labels(
            error_counts,
            user=user,
            entity_name=entity_name,
            error_family=error_family,
            labels=labels,
            related_entity=related_entity,
        )
        persist_error_counts()

    def record_error_count_map(
        *,
        user: str,
        entity_name: str,
        error_family: str,
        counts: dict[str, int],
        related_entity: str | None = None,
    ) -> None:
        """Record multiple quantitative error counts and persist them immediately."""
        _record_error_count_map(
            error_counts,
            user=user,
            entity_name=entity_name,
            error_family=error_family,
            counts=counts,
            related_entity=related_entity,
        )
        persist_error_counts()

    persist_error_counts()

    with (
        open(OUTPUT_TSV_PATHS["diversity"], "w", encoding="utf-8", newline="") as out_diversity_f,
        open(OUTPUT_TSV_PATHS["accuracy"], "w", encoding="utf-8", newline="") as out_accuracy_f,
    ):
        output_file_handles = {
            "diversity": out_diversity_f,
            "accuracy": out_accuracy_f,
        }
        for out_f in output_file_handles.values():
            out_f.write("user_id\titem_id\trank\n")

        max_user_attempts = 3
        effective_user_attempts = max_user_attempts if ENABLE_USER_RETRIES else 1
        heuristic_wrapper_names = set(HEURISTIC_WRAPPER_BY_VARIANT.values())

        for i, (user, recommendation_list) in enumerate(sampled_data, start=1):
            user_start_time = time.time()
            print(f"\n🧠 [ORCHESTRATOR] USER_START index={i} user={user} at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            raw_recommendation_list = recommendation_list
            wrote_outputs = {variant: False for variant in OUTPUT_VARIANTS}
            output_source = "unknown"
            total_orchestrator_request_retries = 0
            user_attempts_used = 0
            response_attempts_used = 0
            final_wrapper_called_tools = set()
            final_wrapper_success_tools = set()
            final_wrapper_error_details = {}
            final_partial_list_keys = {variant: set() for variant in OUTPUT_VARIANTS}
            merge_tools_used_directly = set()
            merge_tools_executed_for_output = set()
            final_recommendation_list = []
            validated_wrapper_output_cache = {}
            output_items_counts = {variant: 0 for variant in OUTPUT_VARIANTS}

            for user_attempt in range(1, effective_user_attempts + 1):
                user_attempts_used = user_attempt
                recommendation_list = []
                local_recommendation_list = []
                local_to_asin = {}
                item_id_mapping_tokens = None
                print(
                    f"🧠 [ORCHESTRATOR] USER_ATTEMPT_START user={user} "
                    f"attempt={user_attempt}/{effective_user_attempts}"
                )

                try:
                    recommendation_list = _normalize_recommendation_list(raw_recommendation_list)
                    final_recommendation_list = recommendation_list
                    if not recommendation_list:
                        raise ValueError(f"Empty recommendation list for user {user}")

                    asin_to_local, local_to_asin = build_local_item_id_maps(recommendation_list)
                    local_recommendation_list = map_item_ids(recommendation_list, asin_to_local)
                    item_id_mapping_tokens = set_current_item_id_mapping(local_to_asin)

                    specialist_agents = create_specialist_agents(
                        agent_specs=agent_specs,
                        model_by_type=specialist_model_by_type,
                        prompt_templates=prompt_templates,
                        tool_map=tool_map
                    )
                    print(f"🧠 [ORCHESTRATOR] SPECIALIST_AGENTS_CREATED names={list(specialist_agents.keys())}")

                    agent_wrappers = create_agent_wrappers(
                        specialist_agents,
                        validated_output_cache=validated_wrapper_output_cache,
                        error_counter=lambda *, user, entity_name, error_family, error_label, related_entity=None, amount=1: record_error_count(
                            user=user,
                            entity_name=entity_name,
                            error_family=error_family,
                            error_label=error_label,
                            related_entity=related_entity,
                            amount=amount,
                        ),
                    )
                    print(f"🧠 [ORCHESTRATOR] SPECIALIST_WRAPPERS_CREATED names={[t.__name__ for t in agent_wrappers]}")
                    wrapper_tool_names = {t.__name__ for t in agent_wrappers}
                    category_wrapper_names = wrapper_tool_names - heuristic_wrapper_names

                    orchestrator_agent_prompt = orchestrator_agent_prompt_template.format(
                        categories=categories,
                        heuristics=heuristics,
                        agent_wrappers=[t.__name__ for t in agent_wrappers]
                    )
                    orchestrator_query = query_template.format(
                        recommendation_list=local_recommendation_list,
                        recommendation_list_json=json.dumps(local_recommendation_list, ensure_ascii=False),
                        user_id=user,
                    )

                    final_ranked_local_items_by_variant = {variant: [] for variant in OUTPUT_VARIANTS}
                    max_response_retries = 10
                    effective_response_retries = max_response_retries if ENABLE_ORCHESTRATOR_RESPONSE_RETRIES else 1
                    max_request_retries = ORCHESTRATOR_MAX_REQUEST_RETRIES
                    base_backoff_s = TRANSIENT_RETRY_BACKOFF_BASE_S
                    max_backoff_s = TRANSIENT_RETRY_BACKOFF_CAP_S

                    for attempt in range(1, effective_response_retries + 1):
                        response_attempts_used = attempt
                        backoff_s = float(base_backoff_s)
                        attempt_wrapper_called_tools = set()
                        attempt_wrapper_success_tools = set()
                        attempt_wrapper_request_args = {}
                        attempt_wrapper_success_outputs = {}
                        attempt_seen_tool_message_keys = set()
                        attempt_dispatcher_execution_keys = set()
                        attempt_merge_execution_keys = set()
                        attempt_wrapper_success_keys = {}
                        attempt_wrapper_error_details = {}
                        attempt_logged_omitted_tools = set()
                        attempt_dispatcher_required_wrappers = set()
                        attempt_dispatcher_output = {}
                        attempt_dispatcher_output_valid = False
                        attempt_merge_executed = False
                        attempt_merge_category_partial_lists = None
                        attempt_merge_category_partial_list_keys = set()
                        attempt_merge_used_wrapper_names_by_variant = {
                            variant: set() for variant in OUTPUT_VARIANTS
                        }
                        attempt_merge_recommendation_list = None
                        attempt_merge_heuristic_ranked_items = {
                            variant: None for variant in OUTPUT_VARIANTS
                        }
                        last_response_text = ""
                        assistant_response_parts = []
                        merge_tool_ranked_items = {variant: [] for variant in OUTPUT_VARIANTS}
                        merge_output_valid = {variant: False for variant in OUTPUT_VARIANTS}
                        recovered_merge_ranked_items = {variant: [] for variant in OUTPUT_VARIANTS}
                        recovered_merge_output_valid = {variant: False for variant in OUTPUT_VARIANTS}
                        recovered_merge_used = False
                        recovered_merge_input_wrappers_by_variant = {
                            variant: set() for variant in OUTPUT_VARIANTS
                        }

                        for request_attempt in range(1, max_request_retries + 1):
                            orchestrator_agent = create_orchestrator_agent(
                                model=orchestrator_model,
                                system_prompt=orchestrator_agent_prompt,
                                tools=orchestrator_tools + agent_wrappers
                            )
                            print(
                                f"🧠 [ORCHESTRATOR] AGENT_CREATED response_attempt={attempt}/{effective_response_retries} "
                                f"request_attempt={request_attempt}/{max_request_retries}\n"
                            )
                            try:
                                for step in orchestrator_agent.stream({
                                    "messages": [{"role": "user", "content": orchestrator_query}]
                                }):
                                    for update in step.values():
                                        for message in update.get("messages", []):
                                            content = getattr(message, "content", None)
                                            if content is None and isinstance(message, dict):
                                                content = message.get("content")
                                            role = _get_message_role(message)
                                            name = _get_message_name(message)
                                            message_tool_call_id = _get_message_tool_call_id(message)
                                            tool_calls = getattr(message, "tool_calls", None)
                                            if tool_calls is None and isinstance(message, dict):
                                                tool_calls = message.get("tool_calls")

                                            if role == "assistant" and tool_calls:
                                                for tool_call in tool_calls:
                                                    tool_name, tool_args = _normalize_tool_call_name_and_args(tool_call)
                                                    if tool_name in wrapper_tool_names:
                                                        normalized_wrapper_args = _normalize_wrapper_request_args(tool_args)
                                                        if normalized_wrapper_args is None:
                                                            print(
                                                                f"⚠️ [ORCHESTRATOR] WRAPPER_CALL_ARGS_INVALID user={user} wrapper={tool_name} "
                                                                f"args=\"{_sanitize_log_value(tool_args, max_len=300)}\""
                                                            )
                                                        else:
                                                            attempt_wrapper_request_args[tool_name] = normalized_wrapper_args
                                                    if tool_name == MERGE_TOOL_NAME and isinstance(tool_args, dict):
                                                        attempt_merge_recommendation_list = _normalize_tool_item_list(
                                                            tool_args.get("recommendation_list")
                                                        )
                                                        (
                                                            attempt_merge_category_partial_lists,
                                                            normalized_category_key_aliases,
                                                        ) = _normalize_merger_category_partial_lists_payload(
                                                            tool_args.get("category_partial_lists"),
                                                            category_wrapper_names=category_wrapper_names,
                                                        )
                                                        for variant in OUTPUT_VARIANTS:
                                                            heuristic_arg_key = FINAL_OUTPUT_KEY_BY_VARIANT[variant]
                                                            attempt_merge_heuristic_ranked_items[variant] = _normalize_tool_item_list(
                                                                tool_args.get(heuristic_arg_key)
                                                            )

                                                        if attempt_merge_category_partial_lists is not None:
                                                            for original_key, canonical_key in sorted(normalized_category_key_aliases.items()):
                                                                print(
                                                                    f"🧠 [ORCHESTRATOR] MERGE_CATEGORY_KEY_NORMALIZED user={user} "
                                                                    f"merge_tool={tool_name} from={original_key} to={canonical_key}"
                                                                )
                                                            attempt_merge_category_partial_list_keys = set(
                                                                attempt_merge_category_partial_lists.keys()
                                                            )
                                                            category_successful_wrappers = {
                                                                wrapper_name
                                                                for wrapper_name in attempt_wrapper_success_outputs
                                                                if wrapper_name not in heuristic_wrapper_names
                                                            }
                                                            omitted_category_wrappers = sorted(
                                                                category_successful_wrappers - attempt_merge_category_partial_list_keys
                                                            )
                                                            for omitted_wrapper in omitted_category_wrappers:
                                                                omission_key = ("category", omitted_wrapper)
                                                                if omission_key in attempt_logged_omitted_tools:
                                                                    continue
                                                                error_info = attempt_wrapper_error_details.get(omitted_wrapper)
                                                                if error_info:
                                                                    omission_reason = f"{error_info['type']}: {error_info['message']}"
                                                                else:
                                                                    omission_reason = "successful_wrapper_not_present_in_category_partial_lists"
                                                                print(
                                                                    f"⚠️ [ORCHESTRATOR] WRAPPER_OMITTED user={user} merge_tool={tool_name} wrapper={omitted_wrapper} "
                                                                    f"reason=\"{_sanitize_log_value(omission_reason, max_len=300)}\""
                                                                )
                                                                attempt_logged_omitted_tools.add(omission_key)
                                                        else:
                                                            print(
                                                                f"⚠️ [ORCHESTRATOR] MERGE_CATEGORY_PARTIAL_LISTS_INVALID user={user} merge_tool={tool_name} "
                                                                f"args=\"{_sanitize_log_value(tool_args.get('category_partial_lists'), max_len=300)}\""
                                                            )

                                                        for variant in OUTPUT_VARIANTS:
                                                            heuristic_wrapper_name = HEURISTIC_WRAPPER_BY_VARIANT[variant]
                                                            heuristic_items = attempt_merge_heuristic_ranked_items[variant]
                                                            if heuristic_items is not None:
                                                                attempt_merge_used_wrapper_names_by_variant[variant] = (
                                                                    set(attempt_merge_category_partial_list_keys)
                                                                    | {heuristic_wrapper_name}
                                                                )
                                                                continue

                                                            attempt_merge_used_wrapper_names_by_variant[variant] = set(
                                                                attempt_merge_category_partial_list_keys
                                                            )
                                                            if heuristic_wrapper_name in attempt_wrapper_success_outputs:
                                                                omission_key = (variant, heuristic_wrapper_name)
                                                                if omission_key in attempt_logged_omitted_tools:
                                                                    continue
                                                                print(
                                                                    f"⚠️ [ORCHESTRATOR] WRAPPER_OMITTED user={user} merge_tool={tool_name} wrapper={heuristic_wrapper_name} "
                                                                    "reason=\"successful_wrapper_not_present_in_merger_inputs\""
                                                                )
                                                                attempt_logged_omitted_tools.add(omission_key)

                                            if role == "assistant" and isinstance(content, str) and content and not tool_calls:
                                                assistant_response_parts.append(content)
                                                last_response_text = "".join(assistant_response_parts)

                                            if role == "tool" and name == "dispatcher" and isinstance(content, str):
                                                dispatcher_message_key = _build_tool_message_key(name, message_tool_call_id, content)
                                                if dispatcher_message_key in attempt_seen_tool_message_keys:
                                                    message.pretty_print()
                                                    print()
                                                    continue
                                                attempt_seen_tool_message_keys.add(dispatcher_message_key)
                                                attempt_dispatcher_execution_keys.add(dispatcher_message_key)
                                                dispatcher_output = extract_partial_lists_from_text(content)
                                                if dispatcher_output is not None:
                                                    attempt_dispatcher_output = dispatcher_output
                                                    attempt_dispatcher_output_valid = True
                                                    attempt_dispatcher_required_wrappers = _dispatch_keys_to_wrapper_names(
                                                        dispatcher_output,
                                                        wrapper_tool_names,
                                                    )
                                                else:
                                                    print(
                                                        f"⚠️ [ORCHESTRATOR] DISPATCHER_OUTPUT_INVALID user={user} "
                                                        f"message=\"{_sanitize_log_value(content, max_len=300)}\""
                                                    )

                                            if role == "tool" and name in wrapper_tool_names and isinstance(content, str):
                                                wrapper_message_key = _build_tool_message_key(name, message_tool_call_id, content)
                                                if wrapper_message_key in attempt_seen_tool_message_keys:
                                                    message.pretty_print()
                                                    print()
                                                    continue
                                                attempt_seen_tool_message_keys.add(wrapper_message_key)
                                                attempt_wrapper_called_tools.add(name)
                                                error_payload = _extract_error_payload(content)
                                                if error_payload:
                                                    attempt_wrapper_error_details[name] = error_payload
                                                    attempt_wrapper_success_tools.discard(name)
                                                    attempt_wrapper_success_outputs.pop(name, None)
                                                    attempt_wrapper_success_keys.pop(name, None)
                                                    error_type = error_payload["type"]
                                                    error_labels = error_payload.get("labels") or []
                                                    if error_type == "invalid_ranked_items":
                                                        record_error_labels(
                                                            user=user,
                                                            entity_name=name,
                                                            error_family="response",
                                                            labels=error_labels or ["invalid_output"],
                                                        )
                                                    elif error_type == "missing_request_payload":
                                                        record_error_count(
                                                            user=user,
                                                            entity_name=name,
                                                            error_family="contract",
                                                            error_label="missing_request_payload",
                                                        )
                                                    elif error_type == "unexpected_error":
                                                        record_error_count(
                                                            user=user,
                                                            entity_name=name,
                                                            error_family="runtime",
                                                            error_label="unexpected_error",
                                                        )
                                                    print(
                                                        f"❌ [SPECIALIST] WRAPPER_TOOL_ERROR user={user} wrapper={name} "
                                                        f"type={error_payload['type']} "
                                                        f"message=\"{error_payload['message']}\" "
                                                        f"labels=\"{', '.join(error_labels) if error_labels else '-'}\""
                                                    )
                                                else:
                                                    attempt_wrapper_success_tools.add(name)
                                                    attempt_wrapper_error_details.pop(name, None)
                                                    attempt_wrapper_success_keys.setdefault(name, set()).add(wrapper_message_key)
                                                    ranked_items = extract_ranked_items_from_text(
                                                        content,
                                                        len(local_recommendation_list),
                                                        allowed_items=local_recommendation_list,
                                                        allow_id_fallback=False,
                                                        truncate_to_max_items=False,
                                                    )
                                                    attempt_wrapper_success_outputs[name] = ranked_items
                                                    print(
                                                        f"🤖 [SPECIALIST] WRAPPER_TOOL_SUCCESS user={user} wrapper={name} "
                                                        f"items={len(ranked_items)}"
                                                    )

                                            if role == "tool" and name == MERGE_TOOL_NAME and isinstance(content, str):
                                                merge_message_key = _build_tool_message_key(name, message_tool_call_id, content)
                                                if merge_message_key in attempt_seen_tool_message_keys:
                                                    message.pretty_print()
                                                    print()
                                                    continue
                                                attempt_seen_tool_message_keys.add(merge_message_key)
                                                attempt_merge_execution_keys.add(merge_message_key)
                                                attempt_merge_executed = True
                                                (
                                                    merge_output_payload,
                                                    parsed_merge_ranked_items,
                                                    parsed_merge_output_valid,
                                                ) = _extract_and_validate_variant_outputs(
                                                    content,
                                                    expected_items=local_recommendation_list,
                                                    expected_len=output_items,
                                                )
                                                if merge_output_payload is None:
                                                    print(
                                                        f"⚠️ [ORCHESTRATOR] MERGER_OUTPUT_INVALID user={user} "
                                                        f"message=\"{_sanitize_log_value(content, max_len=300)}\""
                                                    )
                                                for variant in OUTPUT_VARIANTS:
                                                    merge_output_valid[variant] = parsed_merge_output_valid[variant]
                                                    merge_tool_ranked_items[variant] = parsed_merge_ranked_items[variant]

                                            message.pretty_print()
                                            print()
                                break
                            except TRANSIENT_REQUEST_EXCEPTIONS as e:
                                total_orchestrator_request_retries += 1
                                status = getattr(e, "response", None)
                                status_code = getattr(status, "status_code", None)
                                if status_code is None:
                                    status_code = getattr(e, "status_code", None)
                                is_server_error = status_code is not None and 500 <= status_code < 600
                                is_timeout = isinstance(e, (ReadTimeout, TimeoutError) + OPENAI_TIMEOUT_EXCEPTIONS)
                                is_network = isinstance(e, (ConnectionError, SSLError, ChunkedEncodingError) + OPENAI_NETWORK_EXCEPTIONS)
                                is_malformed_provider_response = isinstance(e, json.JSONDecodeError)
                                if not is_timeout and not is_server_error and not is_network and not is_malformed_provider_response:
                                    raise
                                endpoint_label = _classify_endpoint_error_label(e)
                                if endpoint_label is not None:
                                    record_error_count(
                                        user=user,
                                        entity_name="orchestrator",
                                        error_family="endpoint",
                                        error_label=endpoint_label,
                                    )
                                if request_attempt >= max_request_retries:
                                    print(
                                        f"❌ [ORCHESTRATOR] USER_REQUEST_EXHAUSTED user={user} attempts={max_request_retries} "
                                        f"error={type(e).__name__} message=\"{_sanitize_log_value(e, max_len=300)}\""
                                    )
                                    raise
                                retry_backoff_s = min(backoff_s, max_backoff_s)
                                print(
                                    f"⚠️ [ORCHESTRATOR] ORCH_REQUEST_RETRY user={user} attempt={request_attempt}/{max_request_retries} "
                                    f"error={type(e).__name__} retry_in_s={retry_backoff_s:.2f}"
                                )
                                time.sleep(retry_backoff_s)
                                backoff_s = min(backoff_s * 2, float(max_backoff_s))

                        invalid_reasons = []
                        orchestrator_labels = []
                        dispatcher_execution_count = len(attempt_dispatcher_execution_keys)
                        invalid_wrapper_args = []
                        wrong_wrapper_user_ids = []
                        wrong_wrapper_items = []

                        if dispatcher_execution_count == 0:
                            invalid_reasons.append("dispatcher tool did not execute")
                            orchestrator_labels.append("dispatcher_not_called")
                        elif dispatcher_execution_count != 1:
                            invalid_reasons.append(
                                f"dispatcher tool executed {dispatcher_execution_count} times"
                            )
                            orchestrator_labels.append("dispatcher_called_multiple_times")
                        elif not attempt_dispatcher_output_valid:
                            invalid_reasons.append("dispatcher tool output was missing or invalid")
                            orchestrator_labels.append("dispatcher_output_invalid")

                        missing_required_wrappers = sorted(
                            attempt_dispatcher_required_wrappers - attempt_wrapper_called_tools
                        )
                        if missing_required_wrappers:
                            invalid_reasons.append(
                                "missing specialist wrapper calls for dispatcher subsets: "
                                + ", ".join(missing_required_wrappers)
                            )
                            orchestrator_labels.append("required_wrapper_not_called")

                        required_wrapper_failures = sorted(
                            attempt_dispatcher_required_wrappers - attempt_wrapper_success_tools
                        )
                        if required_wrapper_failures:
                            failure_reasons = []
                            for wrapper_name in required_wrapper_failures:
                                error_info = attempt_wrapper_error_details.get(wrapper_name)
                                if error_info:
                                    failure_reasons.append(f"{wrapper_name} ({error_info['type']})")
                                else:
                                    failure_reasons.append(wrapper_name)
                            invalid_reasons.append(
                                "required specialist wrappers did not produce successful outputs: "
                                + ", ".join(failure_reasons)
                            )
                            orchestrator_labels.append("required_wrapper_failed")

                        for wrapper_name in sorted(attempt_dispatcher_required_wrappers):
                            dispatcher_key = _wrapper_name_to_dispatcher_key(wrapper_name)
                            expected_items = attempt_dispatcher_output.get(dispatcher_key, []) if dispatcher_key else []
                            wrapper_request_args = attempt_wrapper_request_args.get(wrapper_name)

                            if wrapper_request_args is None:
                                invalid_wrapper_args.append(wrapper_name)
                                invalid_reasons.append(
                                    f"missing or invalid wrapper call arguments for {wrapper_name}"
                                )
                                continue

                            if wrapper_request_args["user_id"] != str(user).strip():
                                wrong_wrapper_user_ids.append(wrapper_name)
                                invalid_reasons.append(
                                    f"{wrapper_name} was called with wrong user_id {wrapper_request_args['user_id']}"
                                )

                            if wrapper_request_args["items"] != expected_items:
                                wrong_wrapper_items.append(wrapper_name)
                                invalid_reasons.append(
                                    f"{wrapper_name} was called with items different from dispatcher subset"
                                )

                        if invalid_wrapper_args:
                            orchestrator_labels.append("wrapper_call_args_invalid")
                        if wrong_wrapper_user_ids:
                            orchestrator_labels.append("wrapper_wrong_user_id")
                        if wrong_wrapper_items:
                            orchestrator_labels.append("wrapper_wrong_items")

                        unexpected_successful_wrappers = sorted(
                            attempt_wrapper_success_tools - attempt_dispatcher_required_wrappers
                        )
                        if unexpected_successful_wrappers:
                            invalid_reasons.append(
                                "successful wrapper outputs existed for wrappers not required by dispatcher: "
                                + ", ".join(unexpected_successful_wrappers)
                            )
                            orchestrator_labels.append("unexpected_wrapper_success")

                        duplicated_successful_wrappers = sorted(
                            wrapper_name
                            for wrapper_name, success_keys in attempt_wrapper_success_keys.items()
                            if len(success_keys) > 1
                        )
                        if duplicated_successful_wrappers:
                            invalid_reasons.append(
                                "wrappers returned more than one successful output in the same attempt: "
                                + ", ".join(duplicated_successful_wrappers)
                            )
                            orchestrator_labels.append("wrapper_duplicate_success")

                        merge_missing_input_wrappers = []
                        merge_unexpected_input_wrappers = []
                        merge_actual_inputs_by_wrapper = {
                            wrapper_name: ranked_items
                            for wrapper_name, ranked_items in attempt_wrapper_success_outputs.items()
                        }
                        merge_provided_inputs_by_wrapper = {}
                        merge_exact_swap_pairs = set()
                        merge_wrong_input_wrappers = set()

                        if attempt_merge_category_partial_lists is not None:
                            for wrapper_name, merge_ranked_items in attempt_merge_category_partial_lists.items():
                                merge_provided_inputs_by_wrapper[wrapper_name] = merge_ranked_items

                        for variant in OUTPUT_VARIANTS:
                            heuristic_wrapper_name = HEURISTIC_WRAPPER_BY_VARIANT[variant]
                            merge_heuristic_ranked_items = attempt_merge_heuristic_ranked_items[variant]
                            if merge_heuristic_ranked_items is not None:
                                merge_provided_inputs_by_wrapper[heuristic_wrapper_name] = merge_heuristic_ranked_items

                        merge_actual_wrapper_names = set(merge_actual_inputs_by_wrapper.keys())
                        merge_provided_wrapper_names = set(merge_provided_inputs_by_wrapper.keys())
                        merge_unexpected_input_wrappers = sorted(
                            merge_provided_wrapper_names - merge_actual_wrapper_names
                        )
                        merge_missing_input_wrappers = sorted(
                            merge_actual_wrapper_names - merge_provided_wrapper_names
                        )

                        if merge_unexpected_input_wrappers:
                            invalid_reasons.append(
                                "merger inputs contained unexpected specialist outputs: "
                                + ", ".join(merge_unexpected_input_wrappers)
                            )
                            orchestrator_labels.append("merger_input_unexpected_wrapper")
                        if merge_missing_input_wrappers:
                            invalid_reasons.append(
                                "merger inputs omitted specialist outputs: "
                                + ", ".join(merge_missing_input_wrappers)
                            )
                            orchestrator_labels.append("merger_input_omitted_wrapper")

                        mismatched_merge_wrappers = [
                            wrapper_name
                            for wrapper_name, actual_ranked_items in merge_actual_inputs_by_wrapper.items()
                            if merge_provided_inputs_by_wrapper.get(wrapper_name) != actual_ranked_items
                        ]
                        matched_swap_wrappers = set()

                        for wrapper_name in mismatched_merge_wrappers:
                            if wrapper_name in matched_swap_wrappers:
                                continue
                            provided_ranked_items = merge_provided_inputs_by_wrapper.get(wrapper_name)
                            for other_wrapper_name in mismatched_merge_wrappers:
                                if other_wrapper_name == wrapper_name or other_wrapper_name in matched_swap_wrappers:
                                    continue
                                if (
                                    provided_ranked_items == merge_actual_inputs_by_wrapper.get(other_wrapper_name)
                                    and merge_provided_inputs_by_wrapper.get(other_wrapper_name)
                                    == merge_actual_inputs_by_wrapper.get(wrapper_name)
                                ):
                                    merge_exact_swap_pairs.add(tuple(sorted((wrapper_name, other_wrapper_name))))
                                    matched_swap_wrappers.add(wrapper_name)
                                    matched_swap_wrappers.add(other_wrapper_name)
                                    break

                        merge_wrong_input_wrappers = set(mismatched_merge_wrappers) - matched_swap_wrappers
                        for wrapper_a, wrapper_b in sorted(merge_exact_swap_pairs):
                            invalid_reasons.append(
                                f"merger lists were swapped between {wrapper_a} and {wrapper_b}"
                            )
                            orchestrator_labels.append("merger_lists_swapped")
                        for wrapper_name in sorted(merge_wrong_input_wrappers):
                            invalid_reasons.append(
                                f"merger input for {wrapper_name} did not match the actual wrapper output"
                            )
                            orchestrator_labels.append("merger_wrong_list")

                        merge_execution_count = len(attempt_merge_execution_keys)
                        merge_contract_ready = (
                            merge_execution_count > 0
                            and not merge_missing_input_wrappers
                            and not merge_unexpected_input_wrappers
                            and not merge_exact_swap_pairs
                            and not merge_wrong_input_wrappers
                        )

                        if merge_execution_count == 0:
                            invalid_reasons.append(f"{MERGE_TOOL_NAME} did not execute")
                            orchestrator_labels.append(f"{MERGE_TOOL_NAME}_not_called")
                        else:
                            if merge_execution_count != 1:
                                invalid_reasons.append(
                                    f"{MERGE_TOOL_NAME} executed {merge_execution_count} times"
                                )
                                orchestrator_labels.append(f"{MERGE_TOOL_NAME}_called_multiple_times")
                            if attempt_merge_category_partial_lists is None:
                                invalid_reasons.append(f"{MERGE_TOOL_NAME} call had invalid category_partial_lists payload")
                                orchestrator_labels.append(f"{MERGE_TOOL_NAME}_category_partial_lists_invalid")
                            if attempt_merge_recommendation_list != local_recommendation_list:
                                invalid_reasons.append(
                                    f"{MERGE_TOOL_NAME} did not receive the original recommendation_list"
                                )
                                orchestrator_labels.append(f"{MERGE_TOOL_NAME}_wrong_recommendation_list")

                        for variant in OUTPUT_VARIANTS:
                            if merge_contract_ready and (not merge_tool_ranked_items[variant] or not merge_output_valid[variant]):
                                invalid_reasons.append(f"{MERGE_TOOL_NAME} {variant} output was missing or invalid")
                                orchestrator_labels.append(f"{MERGE_TOOL_NAME}_{variant}_output_invalid")

                        assistant_invalid_reasons = []
                        assistant_tool_call_syntax_leftover = _contains_unexecuted_tool_call_syntax(last_response_text)
                        assistant_output_payload = None
                        assistant_missing_output_keys = []
                        assistant_unexpected_output_keys = []
                        assistant_ranked_items_by_variant = {variant: [] for variant in OUTPUT_VARIANTS}
                        assistant_valid_by_variant = {variant: False for variant in OUTPUT_VARIANTS}
                        assistant_invalid_reasons_by_variant = {variant: [] for variant in OUTPUT_VARIANTS}

                        if assistant_tool_call_syntax_leftover:
                            assistant_invalid_reasons.append("assistant response ended with unexecuted tool-call content")
                            orchestrator_labels.append("assistant_unexecuted_tool_call")
                        else:
                            assistant_output_payload = extract_partial_lists_from_text(last_response_text)
                            expected_output_keys = {
                                FINAL_OUTPUT_KEY_BY_VARIANT[variant]
                                for variant in OUTPUT_VARIANTS
                            }
                            if assistant_output_payload is None:
                                assistant_invalid_reasons.append("assistant final response was missing or invalid")
                                orchestrator_labels.append("assistant_output_invalid")
                            else:
                                payload_keys = set(assistant_output_payload.keys())
                                assistant_missing_output_keys = sorted(expected_output_keys - payload_keys)
                                assistant_unexpected_output_keys = sorted(payload_keys - expected_output_keys)

                                if assistant_missing_output_keys:
                                    assistant_invalid_reasons.append(
                                        "assistant final response was missing expected keys: "
                                        + ", ".join(assistant_missing_output_keys)
                                    )
                                    orchestrator_labels.append("assistant_missing_output_key")
                                if assistant_unexpected_output_keys:
                                    assistant_invalid_reasons.append(
                                        "assistant final response contained unexpected keys: "
                                        + ", ".join(assistant_unexpected_output_keys)
                                    )
                                    orchestrator_labels.append("assistant_unexpected_output_key")

                                for variant in OUTPUT_VARIANTS:
                                    output_key = FINAL_OUTPUT_KEY_BY_VARIANT[variant]
                                    if output_key not in assistant_output_payload:
                                        assistant_invalid_reasons_by_variant[variant] = ["missing_output_key"]
                                        continue
                                    assistant_ranked_items_by_variant[variant] = assistant_output_payload.get(output_key) or []
                                    assistant_valid_by_variant[variant], assistant_invalid_reasons_by_variant[variant] = validate_ranked_items_allow_missing(
                                        local_recommendation_list,
                                        assistant_ranked_items_by_variant[variant],
                                        output_items,
                                        allow_empty=False,
                                    )
                                    if not assistant_valid_by_variant[variant]:
                                        orchestrator_labels.append(f"assistant_{variant}_output_invalid")

                        assistant_merge_mismatches = []
                        for variant in OUTPUT_VARIANTS:
                            if (
                                merge_tool_ranked_items[variant]
                                and assistant_ranked_items_by_variant[variant]
                                and assistant_ranked_items_by_variant[variant] != merge_tool_ranked_items[variant]
                            ):
                                assistant_merge_mismatches.append(variant)
                                orchestrator_labels.append(f"assistant_{variant}_merge_mismatch")

                        if dispatcher_execution_count == 0:
                            record_error_count(user=user, entity_name="dispatcher", error_family="contract", error_label="not_called")
                        elif dispatcher_execution_count != 1:
                            record_error_count(user=user, entity_name="dispatcher", error_family="contract", error_label="called_multiple_times")
                        elif not attempt_dispatcher_output_valid:
                            record_error_count(user=user, entity_name="dispatcher", error_family="contract", error_label="output_invalid")

                        for wrapper_name in missing_required_wrappers:
                            record_error_count(user=user, entity_name=wrapper_name, error_family="contract", error_label="not_called")
                        for wrapper_name in required_wrapper_failures:
                            record_error_count(user=user, entity_name=wrapper_name, error_family="contract", error_label="failed")
                        for wrapper_name in invalid_wrapper_args:
                            record_error_count(user=user, entity_name=wrapper_name, error_family="contract", error_label="call_args_invalid")
                        for wrapper_name in wrong_wrapper_user_ids:
                            record_error_count(user=user, entity_name=wrapper_name, error_family="contract", error_label="wrong_user_id")
                        for wrapper_name in wrong_wrapper_items:
                            record_error_count(user=user, entity_name=wrapper_name, error_family="contract", error_label="wrong_items")
                        for wrapper_name in unexpected_successful_wrappers:
                            record_error_count(user=user, entity_name=wrapper_name, error_family="contract", error_label="unexpected_success")
                        for wrapper_name in duplicated_successful_wrappers:
                            record_error_count(user=user, entity_name=wrapper_name, error_family="contract", error_label="duplicate_success")

                        if merge_unexpected_input_wrappers:
                            record_error_count(
                                user=user,
                                entity_name=MERGE_TOOL_NAME,
                                error_family="contract_count",
                                error_label="unexpected_input",
                                amount=len(merge_unexpected_input_wrappers),
                            )
                        for wrapper_name in merge_unexpected_input_wrappers:
                            record_error_count(
                                user=user,
                                entity_name=MERGE_TOOL_NAME,
                                error_family="contract",
                                error_label="unexpected_input",
                                related_entity=wrapper_name,
                            )
                        if merge_missing_input_wrappers:
                            record_error_count(
                                user=user,
                                entity_name=MERGE_TOOL_NAME,
                                error_family="contract_count",
                                error_label="omitted_input",
                                amount=len(merge_missing_input_wrappers),
                            )
                        for wrapper_name in merge_missing_input_wrappers:
                            record_error_count(
                                user=user,
                                entity_name=MERGE_TOOL_NAME,
                                error_family="contract",
                                error_label="omitted_input",
                                related_entity=wrapper_name,
                            )
                        if merge_exact_swap_pairs:
                            record_error_count(
                                user=user,
                                entity_name=MERGE_TOOL_NAME,
                                error_family="contract_count",
                                error_label="lists_swapped",
                                amount=len(merge_exact_swap_pairs),
                            )
                        for wrapper_a, wrapper_b in sorted(merge_exact_swap_pairs):
                            record_error_count(
                                user=user,
                                entity_name=MERGE_TOOL_NAME,
                                error_family="contract",
                                error_label="lists_swapped",
                                related_entity=f"{wrapper_a}<->{wrapper_b}",
                            )
                        if merge_wrong_input_wrappers:
                            record_error_count(
                                user=user,
                                entity_name=MERGE_TOOL_NAME,
                                error_family="contract_count",
                                error_label="wrong_list",
                                amount=len(merge_wrong_input_wrappers),
                            )
                        for wrapper_name in sorted(merge_wrong_input_wrappers):
                            record_error_count(
                                user=user,
                                entity_name=MERGE_TOOL_NAME,
                                error_family="contract",
                                error_label="wrong_list",
                                related_entity=wrapper_name,
                            )

                        if merge_execution_count == 0:
                            record_error_count(user=user, entity_name=MERGE_TOOL_NAME, error_family="contract", error_label="not_called")
                        else:
                            if merge_execution_count != 1:
                                record_error_count(user=user, entity_name=MERGE_TOOL_NAME, error_family="contract", error_label="called_multiple_times")
                            if attempt_merge_category_partial_lists is None:
                                record_error_count(user=user, entity_name=MERGE_TOOL_NAME, error_family="contract", error_label="category_partial_lists_invalid")
                            if attempt_merge_recommendation_list != local_recommendation_list:
                                record_error_count(user=user, entity_name=MERGE_TOOL_NAME, error_family="contract", error_label="wrong_recommendation_list")

                        for variant in OUTPUT_VARIANTS:
                            if merge_contract_ready and (not merge_tool_ranked_items[variant] or not merge_output_valid[variant]):
                                merge_output_labels = classify_ranked_items_policy_errors(
                                    local_recommendation_list,
                                    merge_tool_ranked_items[variant],
                                    output_items,
                                    allow_missing=True,
                                    allow_empty=False,
                                ) or ["invalid_output"]
                                record_error_labels(
                                    user=user,
                                    entity_name=MERGE_TOOL_NAME,
                                    error_family="response",
                                    labels=merge_output_labels,
                                    related_entity=variant,
                                )
                                record_error_count_map(
                                    user=user,
                                    entity_name=MERGE_TOOL_NAME,
                                    error_family="response_count",
                                    counts=summarize_ranked_items_policy_counts(
                                        local_recommendation_list,
                                        merge_tool_ranked_items[variant],
                                        output_items,
                                        allow_missing=True,
                                        allow_empty=False,
                                    ),
                                    related_entity=variant,
                                )

                        if assistant_tool_call_syntax_leftover:
                            record_error_count(user=user, entity_name="orchestrator", error_family="response", error_label="unexecuted_tool_call")
                        elif assistant_output_payload is None:
                            record_error_count(user=user, entity_name="orchestrator", error_family="response", error_label="invalid_output")
                        else:
                            for missing_key in assistant_missing_output_keys:
                                related_variant = next(
                                    (variant for variant, output_key in FINAL_OUTPUT_KEY_BY_VARIANT.items() if output_key == missing_key),
                                    missing_key,
                                )
                                record_error_count(
                                    user=user,
                                    entity_name="orchestrator",
                                    error_family="response",
                                    error_label="missing_output_key",
                                    related_entity=related_variant,
                                )
                            for unexpected_key in assistant_unexpected_output_keys:
                                record_error_count(
                                    user=user,
                                    entity_name="orchestrator",
                                    error_family="response",
                                    error_label="unexpected_output_key",
                                    related_entity=unexpected_key,
                                )
                            for variant in OUTPUT_VARIANTS:
                                if assistant_invalid_reasons_by_variant[variant] == ["missing_output_key"]:
                                    continue
                                if not assistant_valid_by_variant[variant]:
                                    assistant_output_labels = classify_ranked_items_policy_errors(
                                        local_recommendation_list,
                                        assistant_ranked_items_by_variant[variant],
                                        output_items,
                                        allow_missing=True,
                                        allow_empty=False,
                                    ) or ["invalid_output"]
                                    record_error_labels(
                                        user=user,
                                        entity_name="orchestrator",
                                        error_family="response",
                                        labels=assistant_output_labels,
                                        related_entity=variant,
                                    )
                                    record_error_count_map(
                                        user=user,
                                        entity_name="orchestrator",
                                        error_family="response_count",
                                        counts=summarize_ranked_items_policy_counts(
                                            local_recommendation_list,
                                            assistant_ranked_items_by_variant[variant],
                                            output_items,
                                            allow_missing=True,
                                            allow_empty=False,
                                        ),
                                        related_entity=variant,
                                    )
                        for variant in assistant_merge_mismatches:
                            record_error_count(
                                user=user,
                                entity_name="orchestrator",
                                error_family="response",
                                error_label="merge_mismatch",
                                related_entity=variant,
                            )

                        merger_retry_reasons = []
                        if merge_execution_count == 0:
                            merger_retry_reasons.append("not_called")
                        if merge_unexpected_input_wrappers:
                            merger_retry_reasons.append("unexpected_input")
                        if merge_missing_input_wrappers:
                            merger_retry_reasons.append("missing_input")
                        if merge_exact_swap_pairs:
                            merger_retry_reasons.append("lists_swapped")
                        if merge_wrong_input_wrappers:
                            merger_retry_reasons.append("wrong_list")

                        if merger_retry_reasons:
                            merger_recovery_inputs = _build_merger_recovery_inputs(
                                recommendation_list=local_recommendation_list,
                                wrapper_success_outputs=attempt_wrapper_success_outputs,
                            )
                            recovered_merge_input_wrappers_by_variant = {}
                            recovery_category_wrappers = set(merger_recovery_inputs["category_partial_lists"].keys())
                            for variant in OUTPUT_VARIANTS:
                                recovered_merge_input_wrappers_by_variant[variant] = set(recovery_category_wrappers)
                                heuristic_wrapper_name = HEURISTIC_WRAPPER_BY_VARIANT[variant]
                                if merger_recovery_inputs[FINAL_OUTPUT_KEY_BY_VARIANT[variant]] is not None:
                                    recovered_merge_input_wrappers_by_variant[variant].add(heuristic_wrapper_name)

                            print(
                                f"⚠️ [ORCHESTRATOR] DETERMINISTIC_RETRY_START user={user} "
                                f"target={MERGE_TOOL_NAME} "
                                f"reasons=\"{', '.join(merger_retry_reasons)}\""
                            )
                            try:
                                recovered_merge_text = merger.invoke(merger_recovery_inputs)
                                (
                                    recovered_merge_payload,
                                    candidate_recovered_merge_ranked_items,
                                    candidate_recovered_merge_output_valid,
                                ) = _extract_and_validate_variant_outputs(
                                    recovered_merge_text,
                                    expected_items=local_recommendation_list,
                                    expected_len=output_items,
                                )
                                if recovered_merge_payload is None:
                                    print(
                                        f"⚠️ [ORCHESTRATOR] DETERMINISTIC_RETRY_INVALID_OUTPUT user={user} "
                                        "reason=\"payload missing or invalid\""
                                    )
                                else:
                                    invalid_recovered_variants = [
                                        variant
                                        for variant in OUTPUT_VARIANTS
                                        if not candidate_recovered_merge_output_valid[variant]
                                    ]
                                    if invalid_recovered_variants:
                                        print(
                                            f"⚠️ [ORCHESTRATOR] DETERMINISTIC_RETRY_INVALID_OUTPUT user={user} "
                                            f"reason=\"invalid variants: {', '.join(invalid_recovered_variants)}\""
                                        )
                                    else:
                                        recovered_merge_ranked_items = {
                                            variant: candidate_recovered_merge_ranked_items[variant]
                                            for variant in OUTPUT_VARIANTS
                                        }
                                        recovered_merge_output_valid = {
                                            variant: candidate_recovered_merge_output_valid[variant]
                                            for variant in OUTPUT_VARIANTS
                                        }
                                        recovered_merge_used = True
                                        print(
                                            f"🧠 [ORCHESTRATOR] DETERMINISTIC_RETRY_SUCCESS user={user} "
                                            f"target={MERGE_TOOL_NAME}"
                                        )
                            except Exception as e:
                                print(
                                    f"⚠️ [ORCHESTRATOR] DETERMINISTIC_RETRY_ERROR user={user} "
                                    f"target={MERGE_TOOL_NAME} "
                                    f"error={type(e).__name__} "
                                    f"message=\"{_sanitize_log_value(e, max_len=300)}\""
                                )
                            if not recovered_merge_used:
                                print(
                                    f"❌ [ORCHESTRATOR] DETERMINISTIC_RETRY_FAILED user={user} "
                                    f"target={MERGE_TOOL_NAME}"
                                )

                        final_wrapper_called_tools = set(attempt_wrapper_called_tools)
                        final_wrapper_success_tools = set(attempt_wrapper_success_tools)
                        final_wrapper_error_details = dict(attempt_wrapper_error_details)
                        final_partial_list_keys = {
                            variant: set(attempt_merge_used_wrapper_names_by_variant[variant])
                            for variant in OUTPUT_VARIANTS
                        }
                        merge_tools_executed_for_output = {MERGE_TOOL_NAME} if attempt_merge_executed else set()

                        assistant_all_valid = (
                            not assistant_tool_call_syntax_leftover
                            and assistant_output_payload is not None
                            and not assistant_missing_output_keys
                            and not assistant_unexpected_output_keys
                            and not assistant_merge_mismatches
                            and all(assistant_valid_by_variant[variant] for variant in OUTPUT_VARIANTS)
                        )

                        if recovered_merge_used:
                            if orchestrator_labels or invalid_reasons or assistant_invalid_reasons:
                                assistant_variant_reasons = []
                                for variant in OUTPUT_VARIANTS:
                                    if assistant_invalid_reasons_by_variant[variant]:
                                        assistant_variant_reasons.append(
                                            f"{variant}: {', '.join(assistant_invalid_reasons_by_variant[variant])}"
                                        )
                                print(
                                    f"⚠️ [ORCHESTRATOR] ORCH_INVALID_OUTPUT user={user} attempt={attempt}/{effective_response_retries} "
                                    f"reason=\"{_sanitize_log_value('; '.join(invalid_reasons + assistant_invalid_reasons + assistant_variant_reasons), max_len=500)}\" "
                                    f"labels=\"{', '.join(sorted(set(orchestrator_labels)))}\""
                                )

                            final_ranked_local_items_by_variant = {
                                variant: recovered_merge_ranked_items[variant]
                                for variant in OUTPUT_VARIANTS
                            }
                            final_partial_list_keys = {
                                variant: set(recovered_merge_input_wrappers_by_variant[variant])
                                for variant in OUTPUT_VARIANTS
                            }
                            merge_tools_used_directly.add(MERGE_TOOL_NAME)
                            output_source = "merger_retry_validated"
                        elif merger_retry_reasons:
                            print(
                                f"⚠️ [ORCHESTRATOR] USER_SKIPPED_MERGER_RETRY_FAILED user={user} "
                                f"reasons=\"{', '.join(merger_retry_reasons)}\""
                            )
                            final_ranked_local_items_by_variant = {
                                variant: [] for variant in OUTPUT_VARIANTS
                            }
                            output_source = "merger_retry_failed_skip_user"
                        elif assistant_all_valid:
                            final_ranked_local_items_by_variant = {
                                variant: assistant_ranked_items_by_variant[variant]
                                for variant in OUTPUT_VARIANTS
                            }
                            output_source = "assistant_final"
                        else:
                            if orchestrator_labels or invalid_reasons or assistant_invalid_reasons:
                                assistant_variant_reasons = []
                                for variant in OUTPUT_VARIANTS:
                                    if assistant_invalid_reasons_by_variant[variant]:
                                        assistant_variant_reasons.append(
                                            f"{variant}: {', '.join(assistant_invalid_reasons_by_variant[variant])}"
                                        )
                                print(
                                    f"⚠️ [ORCHESTRATOR] ORCH_INVALID_OUTPUT user={user} attempt={attempt}/{effective_response_retries} "
                                    f"reason=\"{_sanitize_log_value('; '.join(invalid_reasons + assistant_invalid_reasons + assistant_variant_reasons), max_len=500)}\" "
                                    f"labels=\"{', '.join(sorted(set(orchestrator_labels)))}\""
                                )

                            output_source_parts = []
                            for variant in OUTPUT_VARIANTS:
                                assistant_variant_valid = (
                                    not assistant_tool_call_syntax_leftover
                                    and assistant_output_payload is not None
                                    and not assistant_unexpected_output_keys
                                    and FINAL_OUTPUT_KEY_BY_VARIANT[variant] not in assistant_missing_output_keys
                                    and variant not in assistant_merge_mismatches
                                    and assistant_valid_by_variant[variant]
                                )
                                if merge_contract_ready and merge_output_valid[variant]:
                                    final_ranked_local_items_by_variant[variant] = merge_tool_ranked_items[variant]
                                    merge_tools_used_directly.add(MERGE_TOOL_NAME)
                                    output_source_parts.append(f"{variant}=merge_tool_validated")
                                elif assistant_variant_valid:
                                    final_ranked_local_items_by_variant[variant] = assistant_ranked_items_by_variant[variant]
                                    output_source_parts.append(f"{variant}=assistant_final_validated")
                                else:
                                    final_ranked_local_items_by_variant[variant] = []
                                    output_source_parts.append(f"{variant}=empty_output_after_errors")
                            output_source = "; ".join(output_source_parts)

                            if ENABLE_ORCHESTRATOR_RESPONSE_RETRIES and attempt < max_response_retries:
                                continue
                        break

                    for variant in OUTPUT_VARIANTS:
                        ranked_local_items = final_ranked_local_items_by_variant[variant]
                        if not ranked_local_items:
                            print(
                                f"❌ [ORCHESTRATOR] USER_NO_VALID_OUTPUT user={user} variant={variant} "
                                f"attempts={effective_response_retries} user_attempt={user_attempt}/{effective_user_attempts}"
                            )
                            continue

                        final_output_valid, _ = validate_ranked_items_allow_missing(
                            local_recommendation_list,
                            ranked_local_items,
                            output_items,
                            allow_empty=False,
                        )
                        if not final_output_valid:
                            final_output_labels = classify_ranked_items_policy_errors(
                                local_recommendation_list,
                                ranked_local_items,
                                output_items,
                                allow_missing=True,
                                allow_empty=False,
                            ) or ["invalid_output"]
                            print(
                                f"❌ [ORCHESTRATOR] USER_OUTPUT_INVALID user={user} variant={variant} "
                                f"labels=\"{', '.join(final_output_labels)}\""
                            )
                            record_error_labels(
                                user=user,
                                entity_name="orchestrator",
                                error_family="response",
                                labels=final_output_labels,
                                related_entity=variant,
                            )
                            continue

                        if len(ranked_local_items) < output_items:
                            print(
                                f"⚠️ [ORCHESTRATOR] USER_OUTPUT_SHORT user={user} variant={variant} "
                                f"output_items={len(ranked_local_items)} expected_items={output_items}"
                            )

                        ranked_items = map_item_ids(ranked_local_items, local_to_asin)
                        output_items_counts[variant] = len(ranked_items)
                        for idx, item_id in enumerate(ranked_items):
                            rank = len(ranked_items) - idx
                            output_file_handles[variant].write(f"{user}\t{item_id}\t{rank}\n")
                        output_file_handles[variant].flush()
                        wrote_outputs[variant] = True

                    _print_user_summary(
                        user=user,
                        recommendation_list=recommendation_list,
                        output_source=output_source if output_source != "unknown" else "no_valid_output",
                        merge_tools_executed_for_output=merge_tools_executed_for_output,
                        merge_tools_used_directly=merge_tools_used_directly,
                        response_attempts_used=response_attempts_used,
                        total_orchestrator_request_retries=total_orchestrator_request_retries,
                        user_attempts_used=user_attempts_used,
                        final_wrapper_called_tools=final_wrapper_called_tools,
                        final_wrapper_success_tools=final_wrapper_success_tools,
                        final_wrapper_error_details=final_wrapper_error_details,
                        final_partial_list_keys=final_partial_list_keys,
                        output_items_counts=output_items_counts,
                    )
                    break
                except Exception as e:
                    print(
                        f"❌ [ORCHESTRATOR] USER_UNHANDLED_ERROR user={user} user_attempt={user_attempt}/{effective_user_attempts} "
                        f"error={type(e).__name__} message=\"{_sanitize_log_value(e, max_len=300)}\""
                    )
                    traceback.print_exc()
                    record_error_count(
                        user=user,
                        entity_name="orchestrator",
                        error_family="runtime",
                        error_label=f"unhandled_{type(e).__name__}",
                    )
                    output_source = "unhandled_error_no_output"
                    _print_user_summary(
                        user=user,
                        recommendation_list=recommendation_list or final_recommendation_list,
                        output_source=output_source,
                        merge_tools_executed_for_output=merge_tools_executed_for_output,
                        merge_tools_used_directly=merge_tools_used_directly,
                        response_attempts_used=response_attempts_used,
                        total_orchestrator_request_retries=total_orchestrator_request_retries,
                        user_attempts_used=user_attempts_used,
                        final_wrapper_called_tools=final_wrapper_called_tools,
                        final_wrapper_success_tools=final_wrapper_success_tools,
                        final_wrapper_error_details=final_wrapper_error_details,
                        final_partial_list_keys=final_partial_list_keys,
                        output_items_counts=output_items_counts,
                    )
                    break
                finally:
                    clear_current_item_id_mapping(item_id_mapping_tokens)

            user_end_time = time.time()
            user_elapsed = user_end_time - user_start_time

            for variant in OUTPUT_VARIANTS:
                if not wrote_outputs[variant]:
                    print(
                        f"⚠️ [ORCHESTRATOR] USER_OUTPUT_MISSING user={user} variant={variant} "
                        "reason=no_rows_written_no_fallback"
                    )
                    record_error_count(
                        user=user,
                        entity_name="orchestrator",
                        error_family="runtime",
                        error_label="missing_output_no_fallback",
                        related_entity=variant,
                    )

            print(f"\n🧠 [ORCHESTRATOR] USER_COMPLETED user={user} at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"🧠 [ORCHESTRATOR] USER_DURATION user={user} duration={format_duration(user_elapsed)}\n")

    final_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    FINAL_OUTPUT_TSV_PATHS, FINAL_ERROR_TSV_PATH, FINAL_LOG_PATH = _select_available_final_artifact_paths(
        run_output_stem,
        output_dir=OUTPUT_DIR,
        error_dir=ERROR_DIR,
        log_dir=LOG_DIR,
        timestamp=final_timestamp,
    )
    for variant, output_path in list(OUTPUT_TSV_PATHS.items()):
        output_path.replace(FINAL_OUTPUT_TSV_PATHS[variant])
        OUTPUT_TSV_PATHS[variant] = FINAL_OUTPUT_TSV_PATHS[variant]
    ERROR_TSV_PATH.replace(FINAL_ERROR_TSV_PATH)
    ERROR_TSV_PATH = FINAL_ERROR_TSV_PATH
    LOG_PATH.replace(FINAL_LOG_PATH)
    LOG_PATH = FINAL_LOG_PATH

    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\n🧠 [ORCHESTRATOR] RUN_COMPLETED at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🧠 [ORCHESTRATOR] RUN_DURATION duration={format_duration(elapsed)}\n")
    for variant, output_path in OUTPUT_TSV_PATHS.items():
        print(f"🧠 [ORCHESTRATOR] FINAL_OUTPUT_TSV path={output_path} variant={variant}")
    print(f"🧠 [ORCHESTRATOR] FINAL_ERROR_TSV path={ERROR_TSV_PATH}")
    print(f"🧠 [ORCHESTRATOR] FINAL_LOG_FILE path={LOG_PATH}")
    log_stream.flush()
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_stream.close()


if __name__ == "__main__":
    main()
