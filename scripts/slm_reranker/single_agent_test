import yaml, time
from datetime import datetime
from pathlib import Path
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from tools import retrieve_items_metadata
from utils import format_duration


WORKING_DIR = Path(__file__).resolve().parent  # slm_reranker
ROOT_DIR = WORKING_DIR.parent.parent           # SLMRERANKER
CONFIG_PATH = ROOT_DIR / "resources" / "config.yaml"
PROMPTS_PATH = ROOT_DIR / "resources" / "prompts.yaml"


def main():
    """
    Main script to create specialist agents, wrap them as tools, create the orchestrator agent,
    and run the orchestrator on a list of items.
    """
    start_time = time.time()

    # Load configurations
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f) 

    # Load models
    print(f"⏳ Loading models...")
    slm_model = config["models"]["slm_model"]
    slm_num_ctx = config["models"]["slm_num_ctx"]
    slm_num_predict = config["models"]["slm_num_predict"]
    temperature = config["models"]["temperature"]

    # Load prompts
    print("⏳ Loading prompts...")
    with open(PROMPTS_PATH, "r") as f:
        prompts = yaml.safe_load(f)
    print(f"✅ Prompts loaded\n")

    heuristic_agent_prompt_template = prompts["heuristic_agent_prompt_template"]
    query_template = prompts["query_template"]
    
    sampled_items = {
        "AEAYNL4PRQN3DNA42OUY5KLSG3BQ": ["B0B9XJPWVV", "B0BFDTV4T9", "B0BK64KBCC"],
        "AEUKTJWCEJ6UKLZMIYUSCOMLX2NA": ["B00H4DVPOG", "B09HVMVLYG", "B07RW1ZWKL"],
        "AFIZ63V3BGC2RMHVRCVZS4RGBQ3A": ["B0BJTLDK64", "B081SVF6BS", "B0BHZVM2HC"]
    }

    for user, items in sampled_items.items():

        slm = ChatOllama(model=slm_model, temperature=temperature, num_ctx=slm_num_ctx, num_predict=slm_num_predict)
        print(f"✅ SLM model loaded: {slm_model}\n")

        # Create specialist agent
        print("🛠️ Creating specialist agent...")
        heuristic_agent_prompt = heuristic_agent_prompt_template.format(heuristic="fairness")
        specialist_agent = create_agent(
            model=slm,
            tools=[retrieve_items_metadata],
            system_prompt=heuristic_agent_prompt,
            name="heuristic_agent"
        )
        print(f"✅ Specialist Agent created\n")

        # Run
        print(f"🚀 Running @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}...\n")

        print(f"🔍 User {user}: items {items}")

        query = query_template.format(items=items)

        for step in specialist_agent.stream({
            "messages": [{"role": "user", "content": query}]
        }):
            for update in step.values():
                for message in update.get("messages", []):
                    message.pretty_print()
        print(f"✅ Completed user {user} @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\n⏱️ Total execution time: {format_duration(elapsed)}")
    print(f"🏁 Done @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
