from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool
from datetime import datetime
import json

# Reranking Tool

@tool 
def rerank_items(items: list, category: str) -> dict:
    """
    Reranking Tool: sorts a list of items in alfabetical order.
    Return a dictionary with category and sorted list.    
    """
    ranked = sorted(items)
    return {"category": category, "ranked_items": ranked}

# Category agents

home_agent_prompt = (
    "You are a reranker of items of \"home\" category.\n"
    "Rerank the items alphabetically."
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON."
)

home_agent = create_agent(
    model=ChatOllama(model="qwen3:4b-instruct", temperature=0),
    tools=[rerank_items],
    system_prompt=home_agent_prompt,
)

fashion_agent_prompt = (
    "You are a reranker of items of \"fashion\" category.\n"
    "Rerank the items alphabetically."
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON."
)

fashion_agent = create_agent(
    model=ChatOllama(model="qwen3:4b-instruct", temperature=0),
    tools=[rerank_items],
    system_prompt=fashion_agent_prompt,
)

# Test subagents

# home_query = "Alphabetically rerank the following items: table, chair, oven, kutlery."

# for step in home_agent.stream(
#     {"messages": [{"role": "user", "content": home_query}]}
# ):
#     for update in step.values():
#         for message in update.get("messages", []):
#             message.pretty_print()

# fashion_query = "Alphabetically rerank the following items: jeans, skirt, tshirt, gloves."

# for step in home_agent.stream(
#     {"messages": [{"role": "user", "content": fashion_query}]}
# ):
#     for update in step.values():
#         for message in update.get("messages", []):
#             message.pretty_print()


# Wrap up subagents as Tools

@tool
def home_rerank(request: str) -> str:
    """Rerank items of \"home\" category.
    Use this when the user wants to rerank items belonging to the \"home\" category.
    Input: List of items to rerank.
    """
    result = home_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result["messages"][-1].text

@tool
def fashion_rerank(request: str) -> str:
    """Rerank items of \"fashion\" category.
    Use this when the user wants to rerank items belonging to the \"fashion\" category.
    Input: List of items to rerank.
    """
    result = fashion_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result["messages"][-1].text


# Orchestrator

orchestrator_prompt = """
    You are the ORCHESTRATOR agent.
    Read the input list of items.
    Read the Json mapping of items-categories and use it to categorize each item.
    Send the list of all the items of the same category to the corresponding tool 
    ('home_rerank' or 'fashion_rerank'). The list must be a String.            
    Collect all the json responses from the tools.
    Extract each reranked list from each json response, corresponding to "ranked_items" key.
    Combine all reranked lists in a final list, concatenating items of \"home\" category 
    followed by items of \"fashion\" category.
    Return the final combined reranked list as a simple list of items.
"""

orchestrator = create_agent(
    model=ChatOllama(model="qwen2.5:7b-instruct", temperature=0),
    system_prompt=orchestrator_prompt,
    tools=[home_rerank, fashion_rerank],
)

# Query

with open("data/dummy/items-10.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

items_str = ", ".join(items_list)

with open("data/dummy/item_category_mapping.json", "r") as f:
    category_mapping = json.load(f)

mapping_str = json.dumps(category_mapping)

orchestrator_query = f"""Rerank the following items: {items_str}. 
Use the following category mapping to categorize items: {mapping_str}."""

print("🔍 Orchestrator Query: ", orchestrator_query)

# Run

start_time = datetime.now()
print("🚀 Running @", start_time.strftime("%Y-%m-%d %H:%M:%S"))

for step in orchestrator.stream(
    {"messages": [{"role": "user", "content": orchestrator_query}]}
):
    for update in step.values():
        for message in update.get("messages", []):
            message.pretty_print()