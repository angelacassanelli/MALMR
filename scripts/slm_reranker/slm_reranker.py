import yaml, time, random, argparse, json, traceback, re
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
    format_duration,
    extract_partial_lists_from_text,
    extract_ranked_items_from_text,
    extract_items_for_sampled_users,
    map_item_ids,
    validate_ranked_items,
)


WORKING_DIR = Path(__file__).resolve().parent  # slm_reranker
ROOT_DIR = WORKING_DIR.parent.parent           # SLMRERANKER
RESOURCES_PATH = ROOT_DIR / "resources"
CONFIG_PATH = RESOURCES_PATH / "config.yaml"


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
    if re.search(r'"name"\s*:\s*"merger"', stripped) and re.search(r'"arguments"\s*:', stripped):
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
    if not isinstance(items, list):
        return None

    normalized_items = []
    for item in items:
        normalized_item = str(item).strip()
        if not normalized_item:
            return None
        normalized_items.append(normalized_item)
    return normalized_items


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


def _print_user_summary(
    *,
    user: str,
    recommendation_list: list[str],
    output_source: str,
    merger_executed_for_output: bool,
    merger_used_directly: bool,
    response_attempts_used: int,
    total_orchestrator_request_retries: int,
    user_attempts_used: int,
    final_wrapper_called_tools: set[str],
    final_wrapper_success_tools: set[str],
    final_wrapper_error_details: dict,
    final_partial_list_keys: set[str],
    output_items_count: int,
) -> None:
    """Emit a complete per-user summary block."""
    final_omitted_wrappers = sorted(final_wrapper_success_tools - final_partial_list_keys)

    print(
        f"🧠 [ORCHESTRATOR] USER_OUTPUT_SOURCE user={user} source={output_source} "
        f"merger_executed={str(merger_executed_for_output).lower()} "
        f"merger_used_directly={str(merger_used_directly).lower()}"
    )
    print(
        f"📊 [ORCHESTRATOR] USER_SUMMARY user={user} "
        f"input_items={len(recommendation_list)} "
        f"output_source={output_source} "
        f"merger_executed={str(merger_executed_for_output).lower()} "
        f"merger_used_directly={str(merger_used_directly).lower()} "
        f"user_attempts_used={user_attempts_used} "
        f"response_attempts_used={response_attempts_used} "
        f"orchestrator_request_retries={total_orchestrator_request_retries} "
        f"wrappers_called={len(final_wrapper_called_tools)} "
        f"wrappers_succeeded={len(final_wrapper_success_tools)} "
        f"wrappers_failed={len(final_wrapper_error_details)} "
        f"wrappers_omitted={len(final_omitted_wrappers)} "
        f"output_items={output_items_count}"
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
    6. Dispatches user items to specialist agents and merges their outputs.
    7. Streams and prints the orchestrator's responses for each user, with:
       - request retries on network/server errors, and
       - response retries if the final list is missing, invalid, or incomplete.
    8. Writes per-user ranked items to a TSV file named:
       MALMR_{recommendation_method}_{users_file_stem}_{prompts_file_stem}.tsv
    9. Measures and prints execution time per user and overall.

    Output validation and fallback:
    - The final list must be a permutation of the input list (no missing/new IDs, no duplicates).
    - The dispatcher -> specialists -> merger contract is mandatory.
    - After up to 3 failed full-user attempts, the input list is written as a fallback.

    Randomness and reproducibility:

    - A global seed (from `experimental_setup.seed` in config.yaml, default=42)
    is set for any downstream randomness.
    - Model generation is deterministic (`temperature=0`) so outputs are consistent.

    Execution:

    To run the script in background and log output, use:

        nohup python3 -u ./scripts/slm_reranker/slm_reranker.py > ./scripts/slm_reranker/output/output_file.log &

    Example with log name matching the TSV output stem:

        METHOD=itemknn
        USERS_FILE=user_quartiles_sampled_q1.tsv
        PROMPTS_FILE=prompts_v2.yaml
        OUT_STEM="MALMR_${METHOD}_$(basename "${USERS_FILE}" .tsv)_$(basename "${PROMPTS_FILE}" .yaml)"
        nohup python3 -u ./scripts/slm_reranker/slm_reranker.py \
          --recommendation-method "$METHOD" \
          --users-file "$USERS_FILE" \
          --prompts-file "$PROMPTS_FILE" \
          > "./log/${OUT_STEM}.log" 2>&1 &
    """

    start_time = time.time()

    parser = argparse.ArgumentParser(
        description="Run SLM reranker.",
        epilog=(
            "Example log naming:\n"
            "  METHOD=itemknn\n" 
            "  USERS_FILE=user_quartiles_sampled_q1.tsv\n"
            "  OUT_STEM=\"MALMR_${METHOD}_$(basename \"${USERS_FILE}\" .tsv)\"\n"
            "  nohup python3 -u ./scripts/slm_reranker/slm_reranker.py "
            "--recommendation-method \"$METHOD\" --users-file \"$USERS_FILE\" "
            "> ./log/${OUT_STEM}.log 2>&1 &"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--recommendation-method", type=str, required=True,
                        help="Recommendations method (itemknn|userknn).")
    parser.add_argument("--users-file", required=True,
                        help="User file name. Resolved relative to users_path in config.")
    parser.add_argument("--prompts-file", required=True,
                        help="Prompts file name in resources/ (e.g., prompts_v1.yaml, prompts_v2.yaml).")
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

    users_file_path = DATA.get("users_file_path")
    if not users_file_path:
        raise KeyError("❌ Config missing users_file_path")

    # Suffix output with users file stem and prompts file stem
    user_file_stem = Path(args.users_file).stem
    prompts_file_stem = Path(args.prompts_file).stem
    OUTPUT_TSV_PATH = OUTPUT_DIR / f"MALMR_{recommendation_method}_{user_file_stem}_{prompts_file_stem}.tsv"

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
    print(f"🧠 [ORCHESTRATOR] CATEGORIES_LOADED values={categories}")
    print(f"🧠 [ORCHESTRATOR] HEURISTICS_LOADED values={heuristics}")


    ## Specialist agents params
    agent_specs = {c: "category" for c in categories}
    agent_specs.update({h: "heuristic" for h in heuristics})

    ## Load models once per run and reuse the model clients across users.
    llm, slm = load_models(config=CONFIG)

    prompt_templates = {
        "category": category_agent_prompt_template,
        "heuristic": heuristic_agent_prompt_template
    }

    tool_map = {
        "category": [retrieve_item_metadata_for_category, retrieve_user_profile],
        "heuristic": [retrieve_item_metadata_for_heuristic, retrieve_user_profile],
    }

    orchestrator_tools = [dispatcher, merger]

    with open(OUTPUT_TSV_PATH, "w", encoding="utf-8", newline="") as out_f:
        out_f.write("user_id\titem_id\trank\n")

        max_user_attempts = 3

        for i, (user, recommendation_list) in enumerate(sampled_data, start=1):
            user_start_time = time.time()
            print(f"\n🧠 [ORCHESTRATOR] USER_START index={i} user={user} at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            raw_recommendation_list = recommendation_list
            wrote_output = False
            output_source = "unknown"
            total_orchestrator_request_retries = 0
            user_attempts_used = 0
            response_attempts_used = 0
            final_wrapper_called_tools = set()
            final_wrapper_success_tools = set()
            final_wrapper_error_details = {}
            final_partial_list_keys = set()
            merger_used_directly = False
            merger_executed_for_output = False
            final_recommendation_list = []
            validated_wrapper_output_cache = {}

            for user_attempt in range(1, max_user_attempts + 1):
                user_attempts_used = user_attempt
                recommendation_list = []
                local_recommendation_list = []
                local_to_asin = {}
                item_id_mapping_tokens = None
                print(
                    f"🧠 [ORCHESTRATOR] USER_ATTEMPT_START user={user} "
                    f"attempt={user_attempt}/{max_user_attempts}"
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
                        model=slm,
                        prompt_templates=prompt_templates,
                        tool_map=tool_map
                    )
                    print(f"🧠 [ORCHESTRATOR] SPECIALIST_AGENTS_CREATED names={list(specialist_agents.keys())}")

                    agent_wrappers = create_agent_wrappers(
                        specialist_agents,
                        validated_output_cache=validated_wrapper_output_cache,
                    )
                    print(f"🧠 [ORCHESTRATOR] SPECIALIST_WRAPPERS_CREATED names={[t.__name__ for t in agent_wrappers]}")
                    wrapper_tool_names = {t.__name__ for t in agent_wrappers}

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

                    ranked_local_items = []
                    max_response_retries = 10
                    max_request_retries = 10
                    base_backoff_s = 30

                    for attempt in range(1, max_response_retries + 1):
                        response_attempts_used = attempt
                        backoff_s = base_backoff_s
                        attempt_wrapper_called_tools = set()
                        attempt_wrapper_success_tools = set()
                        attempt_wrapper_request_args = {}
                        attempt_wrapper_success_outputs = {}
                        attempt_seen_tool_message_keys = set()
                        attempt_dispatcher_execution_keys = set()
                        attempt_merger_execution_keys = set()
                        attempt_wrapper_success_keys = {}
                        attempt_wrapper_error_details = {}
                        attempt_logged_omitted_tools = set()
                        attempt_partial_list_keys = set()
                        attempt_dispatcher_required_wrappers = set()
                        attempt_dispatcher_output = {}
                        attempt_dispatcher_executed = False
                        attempt_dispatcher_output_valid = False
                        attempt_merger_executed = False
                        attempt_merger_partial_lists = None
                        attempt_merger_recommendation_list = None

                        for request_attempt in range(1, max_request_retries + 1):
                            last_response_text = ""
                            assistant_response_parts = []
                            merger_tool_executed = False
                            merger_tool_ranked_items = []

                            orchestrator_agent = create_orchestrator_agent(
                                model=llm,
                                system_prompt=orchestrator_agent_prompt,
                                tools=orchestrator_tools + agent_wrappers
                            )
                            print(
                                f"🧠 [ORCHESTRATOR] AGENT_CREATED response_attempt={attempt}/{max_response_retries} "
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
                                                    if tool_name == "merger" and isinstance(tool_args, dict):
                                                        attempt_merger_recommendation_list = _normalize_tool_item_list(
                                                            tool_args.get("recommendation_list")
                                                        )
                                                        attempt_merger_partial_lists = _normalize_partial_lists_payload(
                                                            tool_args.get("partial_lists")
                                                        )
                                                        if attempt_merger_partial_lists is not None:
                                                            attempt_partial_list_keys = set(attempt_merger_partial_lists.keys())
                                                            omitted_wrappers = sorted(
                                                                attempt_wrapper_success_tools - attempt_partial_list_keys
                                                            )
                                                            for omitted_wrapper in omitted_wrappers:
                                                                if omitted_wrapper in attempt_logged_omitted_tools:
                                                                    continue
                                                                error_info = attempt_wrapper_error_details.get(omitted_wrapper)
                                                                if error_info:
                                                                    omission_reason = f"{error_info['type']}: {error_info['message']}"
                                                                else:
                                                                    omission_reason = "successful_wrapper_not_present_in_partial_lists"
                                                                print(
                                                                    f"⚠️ [ORCHESTRATOR] WRAPPER_OMITTED user={user} wrapper={omitted_wrapper} "
                                                                    f"reason=\"{_sanitize_log_value(omission_reason, max_len=300)}\""
                                                                )
                                                                attempt_logged_omitted_tools.add(omitted_wrapper)
                                                        else:
                                                            print(
                                                                f"⚠️ [ORCHESTRATOR] MERGER_PARTIAL_LISTS_INVALID user={user} "
                                                                f"args=\"{_sanitize_log_value(tool_args.get('partial_lists'), max_len=300)}\""
                                                            )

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
                                                attempt_dispatcher_executed = True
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
                                                    print(
                                                        f"❌ [SPECIALIST] WRAPPER_TOOL_ERROR user={user} wrapper={name} "
                                                        f"type={error_payload['type']} "
                                                        f"message=\"{error_payload['message']}\""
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
                                                    )
                                                    attempt_wrapper_success_outputs[name] = ranked_items
                                                    print(
                                                        f"🤖 [SPECIALIST] WRAPPER_TOOL_SUCCESS user={user} wrapper={name} "
                                                        f"items={len(ranked_items)}"
                                                    )

                                            if role == "tool" and name == "merger" and isinstance(content, str):
                                                merger_message_key = _build_tool_message_key(name, message_tool_call_id, content)
                                                if merger_message_key in attempt_seen_tool_message_keys:
                                                    message.pretty_print()
                                                    print()
                                                    continue
                                                attempt_seen_tool_message_keys.add(merger_message_key)
                                                attempt_merger_execution_keys.add(merger_message_key)
                                                merger_tool_executed = True
                                                attempt_merger_executed = True
                                                candidate_ranked_items = extract_ranked_items_from_text(
                                                    content,
                                                    output_items,
                                                    allowed_items=local_recommendation_list,
                                                    allow_id_fallback=False,
                                                )
                                                is_merger_valid, _ = validate_ranked_items(
                                                    local_recommendation_list,
                                                    candidate_ranked_items,
                                                    output_items,
                                                )
                                                if is_merger_valid:
                                                    merger_tool_ranked_items = candidate_ranked_items

                                            message.pretty_print()
                                            print()
                                break
                            except (ReadTimeout, TimeoutError, ConnectionError, SSLError, ChunkedEncodingError, HfHubHTTPError, json.JSONDecodeError) as e:
                                total_orchestrator_request_retries += 1
                                status = getattr(e, "response", None)
                                status_code = getattr(status, "status_code", None)
                                is_server_error = status_code is not None and 500 <= status_code < 600
                                is_timeout = isinstance(e, (ReadTimeout, TimeoutError))
                                is_network = isinstance(e, (ConnectionError, SSLError, ChunkedEncodingError))
                                is_malformed_provider_response = isinstance(e, json.JSONDecodeError)
                                if not is_timeout and not is_server_error and not is_network and not is_malformed_provider_response:
                                    raise
                                if request_attempt >= max_request_retries:
                                    print(
                                        f"❌ [ORCHESTRATOR] USER_REQUEST_EXHAUSTED user={user} attempts={max_request_retries} "
                                        f"error={type(e).__name__} message=\"{_sanitize_log_value(e, max_len=300)}\""
                                    )
                                    raise
                                print(
                                    f"⚠️ [ORCHESTRATOR] ORCH_REQUEST_RETRY user={user} attempt={request_attempt}/{max_request_retries} "
                                    f"error={type(e).__name__} retry_in_s={backoff_s}"
                                )
                                time.sleep(backoff_s)
                                backoff_s *= 2

                        invalid_reasons = []
                        dispatcher_execution_count = len(attempt_dispatcher_execution_keys)
                        merger_execution_count = len(attempt_merger_execution_keys)

                        if dispatcher_execution_count == 0:
                            invalid_reasons.append("dispatcher tool did not execute")
                        elif dispatcher_execution_count != 1:
                            invalid_reasons.append(
                                f"dispatcher tool executed {dispatcher_execution_count} times"
                            )
                        elif not attempt_dispatcher_output_valid:
                            invalid_reasons.append("dispatcher tool output was missing or invalid")

                        missing_required_wrappers = sorted(
                            attempt_dispatcher_required_wrappers - attempt_wrapper_called_tools
                        )
                        if missing_required_wrappers:
                            invalid_reasons.append(
                                "missing specialist wrapper calls for dispatcher subsets: "
                                + ", ".join(missing_required_wrappers)
                            )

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

                        for wrapper_name in sorted(attempt_dispatcher_required_wrappers):
                            dispatcher_key = _wrapper_name_to_dispatcher_key(wrapper_name)
                            expected_items = attempt_dispatcher_output.get(dispatcher_key, []) if dispatcher_key else []
                            wrapper_request_args = attempt_wrapper_request_args.get(wrapper_name)

                            if wrapper_request_args is None:
                                invalid_reasons.append(
                                    f"missing or invalid wrapper call arguments for {wrapper_name}"
                                )
                                continue

                            if wrapper_request_args["user_id"] != str(user).strip():
                                invalid_reasons.append(
                                    f"{wrapper_name} was called with wrong user_id {wrapper_request_args['user_id']}"
                                )

                            if wrapper_request_args["items"] != expected_items:
                                invalid_reasons.append(
                                    f"{wrapper_name} was called with items different from dispatcher subset"
                                )

                        unexpected_successful_wrappers = sorted(
                            attempt_wrapper_success_tools - attempt_dispatcher_required_wrappers
                        )
                        if unexpected_successful_wrappers:
                            invalid_reasons.append(
                                "successful wrapper outputs existed for wrappers not required by dispatcher: "
                                + ", ".join(unexpected_successful_wrappers)
                            )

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

                        unexpected_partial_list_wrappers = sorted(
                            attempt_partial_list_keys - attempt_wrapper_success_tools
                        )
                        if unexpected_partial_list_wrappers:
                            invalid_reasons.append(
                                "partial_lists contained wrappers without successful tool outputs: "
                                + ", ".join(unexpected_partial_list_wrappers)
                            )

                        omitted_successful_wrappers = sorted(
                            attempt_wrapper_success_tools - attempt_partial_list_keys
                        )
                        if omitted_successful_wrappers:
                            invalid_reasons.append(
                                "successful wrapper outputs were omitted from partial_lists: "
                                + ", ".join(omitted_successful_wrappers)
                            )

                        if attempt_merger_partial_lists is not None:
                            for wrapper_name in sorted(attempt_wrapper_success_tools):
                                actual_ranked_items = attempt_wrapper_success_outputs.get(wrapper_name)
                                merger_ranked_items = attempt_merger_partial_lists.get(wrapper_name)
                                if actual_ranked_items is None:
                                    invalid_reasons.append(
                                        f"missing recorded successful output for {wrapper_name}"
                                    )
                                    continue
                                if merger_ranked_items != actual_ranked_items:
                                    invalid_reasons.append(
                                        f"merger partial list for {wrapper_name} did not match the actual wrapper output"
                                    )

                        if merger_execution_count == 0:
                            invalid_reasons.append("merger tool did not execute")
                        elif merger_execution_count != 1:
                            invalid_reasons.append(
                                f"merger tool executed {merger_execution_count} times"
                            )
                        elif attempt_merger_partial_lists is None:
                            invalid_reasons.append("merger tool call had invalid partial_lists payload")
                        elif attempt_merger_recommendation_list != local_recommendation_list:
                            invalid_reasons.append("merger tool did not receive the original recommendation_list")
                        elif not merger_tool_ranked_items:
                            invalid_reasons.append("merger tool output was missing or invalid")

                        assistant_ranked_items = []
                        assistant_valid = False
                        assistant_invalid_reasons = []
                        if _contains_unexecuted_tool_call_syntax(last_response_text):
                            assistant_invalid_reasons.append("assistant response ended with unexecuted tool-call content")
                        else:
                            assistant_ranked_items = extract_ranked_items_from_text(
                                last_response_text,
                                output_items,
                                allowed_items=local_recommendation_list,
                                allow_id_fallback=False,
                            )
                            assistant_valid, assistant_invalid_reasons = validate_ranked_items(
                                local_recommendation_list,
                                assistant_ranked_items,
                                output_items,
                            )

                        is_valid = False
                        ranked_local_items = []
                        merger_used_directly = False

                        if invalid_reasons:
                            invalid_reasons.extend(assistant_invalid_reasons)
                        elif assistant_valid and assistant_ranked_items == merger_tool_ranked_items:
                            ranked_local_items = assistant_ranked_items
                            is_valid = True
                        elif merger_tool_ranked_items:
                            switch_reason = "missing_or_invalid_final_assistant_ranking"
                            if assistant_valid and assistant_ranked_items != merger_tool_ranked_items:
                                switch_reason = "assistant_final_did_not_match_merger"
                            print(
                                f"🧠 [ORCHESTRATOR] USER_OUTPUT_SOURCE_SWITCH user={user} "
                                f"source=merger_tool reason=\"{switch_reason}\""
                            )
                            ranked_local_items = merger_tool_ranked_items
                            is_valid = True
                            merger_used_directly = True
                        else:
                            invalid_reasons.extend(assistant_invalid_reasons)

                        final_wrapper_called_tools = set(attempt_wrapper_called_tools)
                        final_wrapper_success_tools = set(attempt_wrapper_success_tools)
                        final_wrapper_error_details = dict(attempt_wrapper_error_details)
                        final_partial_list_keys = set(attempt_partial_list_keys)
                        merger_executed_for_output = attempt_merger_executed

                        if is_valid:
                            output_source = "merger_tool" if merger_used_directly else "assistant_final"
                            break

                        print(
                            f"⚠️ [ORCHESTRATOR] ORCH_INVALID_OUTPUT user={user} attempt={attempt}/{max_response_retries} "
                            f"reason=\"{_sanitize_log_value('; '.join(invalid_reasons), max_len=400)}\""
                        )

                    if not ranked_local_items:
                        print(
                            f"❌ [ORCHESTRATOR] USER_NO_VALID_OUTPUT user={user} "
                            f"attempts={max_response_retries} user_attempt={user_attempt}/{max_user_attempts}"
                        )
                        if user_attempt < max_user_attempts:
                            print(
                                f"⚠️ [ORCHESTRATOR] USER_ATTEMPT_RETRY user={user} "
                                f"attempt={user_attempt}/{max_user_attempts} reason=no_valid_output"
                            )
                            continue
                        print(f"🛟 [ORCHESTRATOR] USER_FALLBACK user={user} source=input_list reason=no_valid_output")
                        ranked_local_items = local_recommendation_list[:output_items]
                        output_source = "input_fallback_no_valid_output"

                    if len(ranked_local_items) < output_items:
                        print(
                            f"⚠️ [ORCHESTRATOR] USER_OUTPUT_SHORT user={user} output_items={len(ranked_local_items)} "
                            f"expected_items={output_items}"
                        )

                    ranked_items = map_item_ids(ranked_local_items, local_to_asin)
                    for idx, item_id in enumerate(ranked_items):
                        rank = output_items - idx
                        out_f.write(f"{user}\t{item_id}\t{rank}\n")
                    out_f.flush()
                    wrote_output = True

                    _print_user_summary(
                        user=user,
                        recommendation_list=recommendation_list,
                        output_source=output_source if output_source != "unknown" else "assistant_final",
                        merger_executed_for_output=merger_executed_for_output,
                        merger_used_directly=merger_used_directly,
                        response_attempts_used=response_attempts_used,
                        total_orchestrator_request_retries=total_orchestrator_request_retries,
                        user_attempts_used=user_attempts_used,
                        final_wrapper_called_tools=final_wrapper_called_tools,
                        final_wrapper_success_tools=final_wrapper_success_tools,
                        final_wrapper_error_details=final_wrapper_error_details,
                        final_partial_list_keys=final_partial_list_keys,
                        output_items_count=len(ranked_items),
                    )
                    break
                except Exception as e:
                    print(
                        f"❌ [ORCHESTRATOR] USER_UNHANDLED_ERROR user={user} user_attempt={user_attempt}/{max_user_attempts} "
                        f"error={type(e).__name__} message=\"{_sanitize_log_value(e, max_len=300)}\""
                    )
                    traceback.print_exc()
                    if user_attempt < max_user_attempts:
                        print(
                            f"⚠️ [ORCHESTRATOR] USER_ATTEMPT_RETRY user={user} "
                            f"attempt={user_attempt}/{max_user_attempts} reason=unhandled_error"
                        )
                        continue

                    print(f"🛟 [ORCHESTRATOR] USER_FALLBACK user={user} source=input_list reason=unhandled_error")
                    fallback_source_items = recommendation_list or _normalize_recommendation_list(raw_recommendation_list)
                    final_recommendation_list = fallback_source_items
                    fallback_items = fallback_source_items[:output_items]
                    for idx, item_id in enumerate(fallback_items):
                        rank = output_items - idx
                        out_f.write(f"{user}\t{item_id}\t{rank}\n")
                    out_f.flush()
                    wrote_output = True
                    output_source = "input_fallback_unhandled_error"
                    _print_user_summary(
                        user=user,
                        recommendation_list=fallback_source_items,
                        output_source=output_source,
                        merger_executed_for_output=merger_executed_for_output,
                        merger_used_directly=merger_used_directly,
                        response_attempts_used=response_attempts_used,
                        total_orchestrator_request_retries=total_orchestrator_request_retries,
                        user_attempts_used=user_attempts_used,
                        final_wrapper_called_tools=final_wrapper_called_tools,
                        final_wrapper_success_tools=final_wrapper_success_tools,
                        final_wrapper_error_details=final_wrapper_error_details,
                        final_partial_list_keys=final_partial_list_keys,
                        output_items_count=len(fallback_items),
                    )
                    break
                finally:
                    clear_current_item_id_mapping(item_id_mapping_tokens)

            user_end_time = time.time()
            user_elapsed = user_end_time - user_start_time

            if not wrote_output:
                fallback_source_items = final_recommendation_list or _normalize_recommendation_list(raw_recommendation_list)
                print(f"🛟 [ORCHESTRATOR] USER_FALLBACK user={user} source=input_list reason=missing_output_after_attempt_loop")
                fallback_items = fallback_source_items[:output_items]
                for idx, item_id in enumerate(fallback_items):
                    rank = output_items - idx
                    out_f.write(f"{user}\t{item_id}\t{rank}\n")
                out_f.flush()
                wrote_output = True
                output_source = "input_fallback_missing_output"
                _print_user_summary(
                    user=user,
                    recommendation_list=fallback_source_items,
                    output_source=output_source,
                    merger_executed_for_output=merger_executed_for_output,
                    merger_used_directly=merger_used_directly,
                    response_attempts_used=response_attempts_used,
                    total_orchestrator_request_retries=total_orchestrator_request_retries,
                    user_attempts_used=user_attempts_used,
                    final_wrapper_called_tools=final_wrapper_called_tools,
                    final_wrapper_success_tools=final_wrapper_success_tools,
                    final_wrapper_error_details=final_wrapper_error_details,
                    final_partial_list_keys=final_partial_list_keys,
                    output_items_count=len(fallback_items),
                )

            print(f"\n🧠 [ORCHESTRATOR] USER_COMPLETED user={user} at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"🧠 [ORCHESTRATOR] USER_DURATION user={user} duration={format_duration(user_elapsed)}\n")

    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\n🧠 [ORCHESTRATOR] RUN_COMPLETED at={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🧠 [ORCHESTRATOR] RUN_DURATION duration={format_duration(elapsed)}\n")


if __name__ == "__main__":
    main()
