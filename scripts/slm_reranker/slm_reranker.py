import json, yaml, time
from urllib import response
from datetime import datetime
from pathlib import Path
from langchain_ollama import ChatOllama
from tools import dispatcher, merger, retrieve_items_metadata, retrieve_user_profile
from agents import create_specialist_agents, create_orchestrator_agent
from agent_wrappers import create_agent_wrappers
from utils import format_duration, sample_user_items_as_string
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline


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

    # Load data 
    data = config["data"]
    recommendations = data["recommendations"]
    method = recommendations["recommendations_method"]
    method_paths = {
        "itemknn": recommendations["itemknn_path"],
        "bprmf": recommendations["bprmf_path"],
    }

    if method not in method_paths:
        raise ValueError(f"❌ Invalid method '{method}'. Use 'itemknn' or 'bprmf'.")

    n_users = config["n_users"]
    n_items = config["n_items"]
    
    recommendations_path = ROOT_DIR / method_paths[method]
    print(f"\n⏳ Sampling recommendation items from {recommendations_path}...")
    sampled_items = sample_user_items_as_string(recommendations_path, n_users=n_users, n_items=n_items)
    print(f"✅ Sampled recommendations for users IDs:  {list(sampled_items.keys())}\n")


    # Load models
    print(f"⏳ Loading models...")
    llm_model = config["models"]["llm_model"]
    slm_model = config["models"]["slm_model"]
    llm_num_ctx = config["models"]["llm_num_ctx"]
    slm_num_ctx = config["models"]["slm_num_ctx"]
    llm_num_predict = config["models"]["llm_num_predict"]
    slm_num_predict = config["models"]["slm_num_predict"]
    temperature = config["models"]["temperature"]

    hf_llm_model = config["models"]["hf_llm_model"]
    hf_slm_model = config["models"]["hf_slm_model"]
    hf_task = config["models"]["hf_task"]
    hf_max_new_tokens = config["models"]["hf_max_new_tokens"]


    # Load prompts
    print("⏳ Loading prompts...")
    with open(PROMPTS_PATH, "r") as f:
        prompts = yaml.safe_load(f)
    print(f"✅ Prompts loaded\n")

    category_agent_prompt_template = prompts["category_agent_prompt_template"]
    heuristic_agent_prompt_template = prompts["heuristic_agent_prompt_template"]
    orchestrator_agent_prompt_template = prompts["orchestrator_agent_prompt"]
    query_template = prompts["query_template"]

    
    # Load categories and heuristics
    print("⏳ Loading categories and heuristics...")
    categories = config.get("categories", [])
    heuristics = config.get("heuristics", [])

    print(f"✅ Categories loaded: {categories}")
    print(f"✅ Heuristics loaded: {heuristics}\n")


    # Create specialist agents
    print("🛠️ Creating specialist agents...")

    agent_specs = {c: "category" for c in categories}
    agent_specs.update({h: "heuristic" for h in heuristics})

    prompt_templates = {
        "category": category_agent_prompt_template,
        "heuristic": heuristic_agent_prompt_template
    }

    tool_map = {
        "category": [retrieve_items_metadata, retrieve_user_profile],
        "heuristic": [retrieve_items_metadata, retrieve_user_profile]
    }

    orchestrator_tools = [dispatcher, merger]

    for user, info in sampled_items.items():

        llm = ChatOllama(model=llm_model, temperature=temperature, num_ctx=llm_num_ctx, num_predict=llm_num_predict)
        slm = ChatOllama(model=slm_model, temperature=temperature, num_ctx=slm_num_ctx, num_predict=slm_num_predict)

        # Using HuggingFace Endpoint
        # llm = ChatHuggingFace(
        #     llm = HuggingFaceEndpoint(
        #         repo_id=hf_llm_model,
        #         task=hf_task,
        #         max_new_tokens=hf_max_new_tokens,
        #         temperature=temperature,
        #     )
        # )

        # slm = ChatHuggingFace(
        #     llm = HuggingFaceEndpoint(
        #         repo_id=hf_slm_model,
        #         task=hf_task,
        #         max_new_tokens=hf_max_new_tokens,
        #         temperature=temperature,
        #     )
        # )

        # Using HuggingFace Pipeline (local)
        # llm = ChatHuggingFace(
        #     llm = HuggingFacePipeline.from_model_id(
        #         model_id=hf_llm_model,
        #         task=hf_task,
        #         pipeline_kwargs=dict(
        #             max_new_tokens=hf_max_new_tokens                    
        #         )
        #     )
        # )

        # slm = ChatHuggingFace(
        #     llm = HuggingFacePipeline.from_model_id(
        #         model_id=hf_slm_model,
        #         task=hf_task,
        #         pipeline_kwargs=dict(
        #             max_new_tokens=hf_max_new_tokens,                    
        #         )
        #     )
        # )

        print(f"✅ LLM model loaded: {hf_llm_model}")
        print(f"✅ SLM model loaded: {hf_slm_model}\n")
    
        specialist_agents = create_specialist_agents(
            agent_specs=agent_specs,
            model=slm,
            prompt_templates=prompt_templates,
            tool_map=tool_map
        )

        print(f"✅ Specialist Agents created: {list(specialist_agents.keys())}\n")


        # Wrap specialist agents as tools
        print("🛠️ Wrapping specialist agents as tools...")

        agent_wrappers = create_agent_wrappers(specialist_agents)

        print(f"✅ Specialist Agent-Wrappers created: {[t.__name__ for t in agent_wrappers]}\n")

        # Orchestrator params
        orchestrator_agent_prompt = orchestrator_agent_prompt_template.format(
            categories=categories,
            heuristics=heuristics,
            agent_wrappers=[t.__name__ for t in agent_wrappers]
        )

        # Execute orchestrator
        print(f"🚀 Running orchestrator @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}...\n")

        count = info['count']
        items = info['items']
        print(f"🔍 User {user} (items count: {count}): {items}")

        # Prepare the query for orchestrator
        orchestrator_query = query_template.format(items=items)
        # print(f"🔍 Orchestrator Query: {orchestrator_query}\n")

        # Create orchestrator agent
        print("🛠️ Creating orchestrator agent...")
        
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
        print(f"✅ Completed user {user} @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\n⏱️ Total execution time: {format_duration(elapsed)}")
    print(f"🏁 Done @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
