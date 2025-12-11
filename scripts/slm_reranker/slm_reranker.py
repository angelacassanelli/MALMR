import json
import yaml
from datetime import datetime
from pathlib import Path
from langchain_ollama import ChatOllama
from langchain.tools import tool

# Import tools and agent utilities
from tools import controller, dispatcher, merger, category_reranker, heuristic_reranker
from agents import create_specialist_agents, create_orchestrator_agent
from agent_wrappers import create_agent_wrappers

BASE_DIR = Path(__file__).resolve().parent

CONFIG_PATH = Path("resources") / "config.yaml"
PROMPTS_PATH = Path("resources") / "prompts.yaml"
DUMMY_DATA_PATH = Path("data") / "dummy"
ITEMS_PATH = DUMMY_DATA_PATH / "items-10.txt"
MAPPING_PATH = DUMMY_DATA_PATH / "item_category_mapping.json"

def main():
    """
    Main script to create specialist agents, wrap them as tools, create the orchestrator agent,
    and run the orchestrator on a list of items using category mapping.
    """

    # -----------------------------------
    # Load configuration and models
    # -----------------------------------
    print("⏳ Loading configuration and models...")

    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    llm_model = config["models"]["llm_model"]
    slm_model = config["models"]["slm_model"]
    temperature = config["models"]["temperature"]

    llm = ChatOllama(model=llm_model, temperature=temperature)
    slm = ChatOllama(model=slm_model, temperature=temperature)

    print(f"✅ LLM model loaded: {llm_model}")
    print(f"✅ SLM model loaded: {slm_model}")

    # -----------------------------------
    # Load prompts
    # -----------------------------------
    print("⏳ Loading prompts...")
    with open(PROMPTS_PATH, "r") as f:
        prompts = yaml.safe_load(f)

    category_agent_prompt_template = prompts["category_agent_prompt_template"]
    heuristic_agent_prompt_template = prompts["heuristic_agent_prompt_template"]
    orchestrator_agent_prompt = prompts["orchestrator_agent_prompt"]
    query_template = prompts["query_template"]

    # -----------------------------------
    # Load categories and heuristics
    # -----------------------------------
    categories = config.get("categories", [])
    heuristics = config.get("heuristics", [])

    print(f"🔍 Categories: {categories}")
    print(f"🔍 Heuristics: {heuristics}")

    # -----------------------------------
    # Load input items and mapping
    # -----------------------------------
    print("⏳ Loading input items and category mapping...")

    with open(ITEMS_PATH, "r") as f:
        input_items_list = [line.strip() for line in f if line.strip()]

    input_items_str = ", ".join(input_items_list)

    with open(MAPPING_PATH, "r") as f:
        item_category_mapping = json.load(f)

    item_category_mapping_str = json.dumps(item_category_mapping)

    # -----------------------------------
    # Create specialist agents
    # -----------------------------------
    print("🛠️ Creating specialist agents...")

    agent_specs = {c: "category" for c in categories}
    #agent_specs.update({h: "heuristic" for h in heuristics})

    prompt_templates = {
        "category": category_agent_prompt_template,
        "heuristic": heuristic_agent_prompt_template
    }

    tool_map = {
        "category": category_reranker,
        "heuristic": heuristic_reranker
    }

    specialist_agents = create_specialist_agents(
        agent_specs=agent_specs,
        model=slm,
        prompt_templates=prompt_templates,
        tool_map=tool_map
    )

    print(f"✅ Specialist Agents created: {list(specialist_agents.keys())}")

    # -----------------------------------
    # Wrap specialist agents as tools
    # -----------------------------------
    print("🛠️ Wrapping specialist agents as tools...")

    agent_wrappers = create_agent_wrappers(specialist_agents)

    print(f"✅ Specialist Agent-Wrappers created: {[t.__name__ for t in agent_wrappers]}")

    # -----------------------------------
    # Create orchestrator agent
    # -----------------------------------
    print("🛠️ Creating orchestrator agent...")

    orchestrator_agent = create_orchestrator_agent(
        model=llm,
        system_prompt=orchestrator_agent_prompt,
        tools=agent_wrappers
    )

    # -----------------------------------
    # Prepare the query for orchestrator
    # -----------------------------------
    orchestrator_query = query_template.format(
        input_items=input_items_str,
        item_category_mapping=item_category_mapping_str
    )

    print("🚀 Running orchestrator...")
    print(f"🔍 Orchestrator Query: {orchestrator_query}")

    # -----------------------------------
    # Execute orchestrator
    # -----------------------------------
    for step in orchestrator_agent.stream({
        "messages": [{"role": "user", "content": orchestrator_query}]
    }):
        for update in step.values():
            for message in update.get("messages", []):
                message.pretty_print()


if __name__ == "__main__":
    main()
