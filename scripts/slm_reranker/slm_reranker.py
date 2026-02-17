import yaml, time, random, argparse
from requests.exceptions import ReadTimeout, ConnectionError, SSLError, ChunkedEncodingError
from huggingface_hub.utils import HfHubHTTPError
from datetime import datetime
from pathlib import Path
from agents import create_specialist_agents, create_orchestrator_agent
from agent_wrappers import create_agent_wrappers
from models import load_models
from tools import (
    dispatcher,
    merger,
    retrieve_item_metadata_for_category,
    retrieve_item_metadata_for_heuristic,
    retrieve_user_profile,
)
from utils import (
    format_duration,
    extract_ranked_items_from_text,    
    extract_items_for_sampled_users,
    validate_ranked_items,
)


WORKING_DIR = Path(__file__).resolve().parent  # slm_reranker
ROOT_DIR = WORKING_DIR.parent.parent           # SLMRERANKER
RESOURCES_PATH = ROOT_DIR / "resources"
CONFIG_PATH = RESOURCES_PATH / "config.yaml"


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
    - After 10 failed attempts, the input list is written as a fallback.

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
                        help="Recommendations method (itemknn|userknn|bprmf|multivae).")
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
        "userknn": RECOMMENDATIONS.get("userknn_path"),
        "bprmf": RECOMMENDATIONS.get("bprmf_path"),
        "multivae": RECOMMENDATIONS.get("multivae_path")
    }
    recommendation_method = args.recommendation_method

    if recommendation_method not in recommendation_method_paths:
        raise ValueError(f"❌ Invalid method '{recommendation_method}'. Use 'itemknn', 'userknn', 'bprmf', or 'multivae'.")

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
    print(f"✅ Loaded users from {args.users_file}")


    ## Load prompts
    prompts_path = RESOURCES_PATH / args.prompts_file
    with open(prompts_path, "r") as f:
        prompts = yaml.safe_load(f)
    print(f"✅ Prompts loaded from {prompts_path}")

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
    print(f"✅ Categories loaded: {categories}")
    print(f"✅ Heuristics loaded: {heuristics}")


    ## Specialist agents params
    agent_specs = {c: "category" for c in categories}
    agent_specs.update({h: "heuristic" for h in heuristics})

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

        for i, (user, recommendation_list) in enumerate(sampled_data, start=1):
            user_start_time = time.time()
            print(f"\n🚀 #{i} Starting user {user} @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

            ## Load models
            llm, slm = load_models(config=CONFIG)

            ## Create specialist agents
            specialist_agents = create_specialist_agents(
                agent_specs=agent_specs,
                model=slm,
                prompt_templates=prompt_templates,
                tool_map=tool_map
            )
            print(f"✅ Specialist Agents created: {list(specialist_agents.keys())}")

            ## Wrap specialist agents as tools
            agent_wrappers = create_agent_wrappers(specialist_agents)
            print(f"✅ Specialist Agent-Wrappers created: {[t.__name__ for t in agent_wrappers]}")

            ## Orchestrator params
            orchestrator_agent_prompt = orchestrator_agent_prompt_template.format(
                categories=categories,
                heuristics=heuristics,
                agent_wrappers=[t.__name__ for t in agent_wrappers]
            )
            orchestrator_query = query_template.format(recommendation_list=recommendation_list, user_id=user)

            # Retry orchestration if the model returns no list or an incomplete list.
            ranked_items = []
            max_response_retries = 10

            # Retry the underlying request on network/server errors with backoff.
            max_request_retries = 10
            base_backoff_s = 30

            for attempt in range(1, max_response_retries + 1):
                last_response_text = ""
                backoff_s = base_backoff_s
                for request_attempt in range(1, max_request_retries + 1):
                    ## Create orchestrator agent (recreated on each network retry)
                    orchestrator_agent = create_orchestrator_agent(
                        model=llm,
                        system_prompt=orchestrator_agent_prompt,
                        tools=orchestrator_tools + agent_wrappers
                    )
                    print(
                        f"✅ Orchestrator agent created (attempt {attempt}/{max_response_retries}, "
                        f"request {request_attempt}/{max_request_retries})\n"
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
                                    if content:
                                        last_response_text = content
                                    message.pretty_print()
                        break
                    except (ReadTimeout, TimeoutError, ConnectionError, SSLError, ChunkedEncodingError, HfHubHTTPError) as e:
                        status = getattr(e, "response", None)
                        status_code = getattr(status, "status_code", None)
                        is_server_error = status_code is not None and 500 <= status_code < 600
                        is_timeout = isinstance(e, (ReadTimeout, TimeoutError))
                        is_network = isinstance(e, (ConnectionError, SSLError, ChunkedEncodingError))
                        if not is_timeout and not is_server_error and not is_network:
                            raise
                        if request_attempt >= max_request_retries:
                            print(
                                f"❌ Request error for user {user} after {max_request_retries} attempts: "
                                f"{type(e).__name__}: {e}"
                            )
                            raise
                        print(
                            f"⚠️ Request error for user {user} (attempt {request_attempt}/{max_request_retries}): "
                            f"{type(e).__name__}. Retrying in {backoff_s}s..."
                        )
                        time.sleep(backoff_s)
                        backoff_s *= 2

                # Extract ranked items from the final response
                ranked_items = extract_ranked_items_from_text(last_response_text, output_items)
                is_valid, invalid_reasons = validate_ranked_items(
                    recommendation_list, ranked_items, output_items
                )
                if is_valid:
                    break
                print(
                    f"⚠️ Invalid output for user {user} (attempt {attempt}/{max_response_retries}): "
                    f"{'; '.join(invalid_reasons)}. Retrying..."
                )

            if not ranked_items:
                print(f"❌ No valid output for user {user} after {max_response_retries} attempts.")
                print(f"🛟 Falling back to input list for user {user}.")
                ranked_items = recommendation_list[:output_items]
            if len(ranked_items) < output_items:
                print(
                    f"⚠️ Output list has only {len(ranked_items)} items for user {user} "
                    f"(expected {output_items})."
                )
            for idx, item_id in enumerate(ranked_items):
                rank = output_items - idx
                out_f.write(f"{user}\t{item_id}\t{rank}\n")

            user_end_time = time.time()
            user_elapsed = user_end_time - user_start_time

            print(f"\n🏁 Completed user {user} @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"    ⏱️ Execution time for user {user}: {format_duration(user_elapsed)}\n")
            out_f.flush()

    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\n🏁 Done @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"    ⏱️ Total execution time: {format_duration(elapsed)}\n")


if __name__ == "__main__":
    main()
