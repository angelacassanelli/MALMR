import yaml, time, random
from datetime import datetime
from pathlib import Path
from agents import create_specialist_agents, create_orchestrator_agent
from agent_wrappers import create_agent_wrappers
from models import load_models
from tools import dispatcher, merger, retrieve_item_metadata, retrieve_user_profile
from utils import format_duration, extract_items_for_sampled_users, extract_items_for_sampled_users_from_quartiles, extract_items_for_users_from_quartiles_with_sampling


WORKING_DIR = Path(__file__).resolve().parent  # slm_reranker
ROOT_DIR = WORKING_DIR.parent.parent           # SLMRERANKER
CONFIG_PATH = ROOT_DIR / "resources" / "config.yaml"
PROMPTS_PATH = ROOT_DIR / "resources" / "prompts.yaml"


def main():
    """
    Main script to run the multi-agent reranking pipeline.

    This script performs the following steps:

    1. Loads configuration and recommendations data from YAML/TSV files.
    2. Samples a set of users and their input items, with a fixed seed for
    reproducibility.
    3. Loads prompt templates, categories, and heuristics.
    4. Creates specialist agents (category or heuristic) and wraps them as tools.
    5. Creates an orchestrator agent that coordinates the specialists.
    6. Dispatches user items to specialist agents and merges their outputs.
    7. Streams and prints the orchestrator's responses for each user.
    8. Measures and prints execution time per user and overall.

    Randomness and reproducibility:

    - A global seed (from `experimental_setup.seed` in config.yaml, default=42)
    ensures that user sampling is repeatable.
    - The seed is updated per user (`seed + hash(user)`) to generate different
    random items per user, but still reproducible across runs.
    - Model generation is deterministic (`temperature=0`) so outputs are consistent.

    Execution:

    To run the script in background and log output, use:

        nohup python3 -u ./scripts/slm_reranker/slm_reranker.py > ./scripts/slm_reranker/output/output_file.log &
    """

    start_time = time.time()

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
    recommendation_method = RECOMMENDATIONS.get("recommendations_method")

    if recommendation_method not in recommendation_method_paths:
        raise ValueError(f"❌ Invalid method '{recommendation_method}'. Use 'itemknn', 'userknn', 'bprmf', or 'multivae'.")

    recommendations_path = ROOT_DIR / recommendation_method_paths[recommendation_method]
    
    sampled_users_path = ROOT_DIR / DATA.get("sampled_users_path")

    ## Load experimental setup
    EXPERIMENTAL_SETUP = CONFIG.get("experimental_setup")
    
    n_users = EXPERIMENTAL_SETUP.get("n_users", 1)
    n_users_per_quartile = EXPERIMENTAL_SETUP.get("n_users_per_quartile", 25)
    n_input_items = EXPERIMENTAL_SETUP.get("n_input_items", 20)

    SEED = EXPERIMENTAL_SETUP.get("seed", 42) 
    random.seed(SEED) 

    # sampled_data = extract_items_for_sampled_users(recommendations_path, n_users=n_users, n_input_items=n_input_items) # use for random users sampling from all recommendations
    # sampled_data = extract_items_for_users_from_quartiles_with_sampling(recommendations_path, sampled_users_path, n_users_per_quartile=n_users_per_quartile, n_input_items=n_input_items) # use for sampling users per quartiles
    sampled_data = extract_items_for_sampled_users_from_quartiles(recommendations_path, sampled_users_path, n_input_items=n_input_items) # use for all (already) sampled users per quartiles
    print(f"✅ Sampled recommendations from {recommendations_path} for users IDs: {list(sampled_data.keys())}")


    ## Load prompts
    with open(PROMPTS_PATH, "r") as f:
        prompts = yaml.safe_load(f)
    print(f"✅ Prompts loaded from {PROMPTS_PATH}")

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
        "category": [retrieve_item_metadata, retrieve_user_profile],
        "heuristic": [retrieve_item_metadata, retrieve_user_profile]
    }

    orchestrator_tools = [dispatcher, merger]

    for i, (user, recommendation_list) in enumerate(sampled_data.items(), start=1):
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

        ## Create orchestrator agent        
        orchestrator_agent = create_orchestrator_agent(
            model=llm,
            system_prompt=orchestrator_agent_prompt,
            tools=orchestrator_tools + agent_wrappers
        )
        print(f"✅ Orchestrator agent created\n")

        for step in orchestrator_agent.stream({
            "messages": [{"role": "user", "content": orchestrator_query}]
        }):
            for update in step.values():
                for message in update.get("messages", []):
                    message.pretty_print()

        user_end_time = time.time()
        user_elapsed = user_end_time - user_start_time

        print(f"\n🏁 Completed user {user} @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"    ⏱️ Execution time for user {user}: {format_duration(user_elapsed)}\n")

    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\n🏁 Done @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"    ⏱️ Total execution time: {format_duration(elapsed)}\n")


if __name__ == "__main__":
    main()
