from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool
from deepagents import create_deep_agent
from datetime import datetime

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

home_sub_agent = {
    "name": "home_sub_agent",
    "description": "Ssed to rerank items of 'home' category",
    "system_prompt": home_agent_prompt,
    "tools": [rerank_items],
    "model": ChatOllama(model="qwen3:1.7b", temperature=0)
}

fashion_agent_prompt = (
    "You are a reranker of items of \"fashion\" category.\n"
    "Rerank the items alphabetically."
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON."
)


fashion_sub_agent = {
    "name": "fashion_sub_agent",
    "description": "Ssed to rerank items of 'fashion' category",
    "system_prompt": fashion_agent_prompt,
    "tools": [rerank_items],
    "model": ChatOllama(model="qwen3:1.7b", temperature=0)
}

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

# @tool
# def home_rerank(request: str) -> str:
#     """Rerank items of \"home\" category.
#     Use this when the user wants to rerank items belonging to the \"home\" category.
#     Input: List of items to rerank.
#     """
#     result = home_agent.invoke({
#         "messages": [{"role": "user", "content": request}]
#     })
#     return result["messages"][-1].text

# @tool
# def fashion_rerank(request: str) -> str:
#     """Rerank items of \"fashion\" category.
#     Use this when the user wants to rerank items belonging to the \"fashion\" category.
#     Input: List of items to rerank.
#     """
#     result = fashion_agent.invoke({
#         "messages": [{"role": "user", "content": request}]
#     })
#     return result["messages"][-1].text


# Orchestrator

orchestrator_prompt = """
    You are the ORCHESTRATOR agent.
    Read the input list of items.
    Categorize each item as either 'home' or 'fashion'. If unsure, skip that item.
    Send the list of all the items of the same category to the corresponding sub-agent 
    ('home_sub_agent' or 'fashion_sub_agent'). The list must be a String.            
    Collect all the json responses from the sub-agents.
    Extract each reranked list from each json response, corresponding to "ranked_items" key.
    Combine all reranked lists in a final list, concatenating items of \"home\" category 
    followed by items of \"fashion\" category.
    Return the final combined reranked list as a simple list of items.
"""

orchestrator = create_deep_agent(
    model=ChatOllama(model="qwen3:4b", temperature=0),
    system_prompt=orchestrator_prompt,
    subagents=[home_sub_agent, fashion_sub_agent]
)

# Query

with open("data/recommendations/items-10.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

items_str = ", ".join(items_list)

orchestrator_query = f"Rerank the following items: {items_str}."

print("🔍 Orchestrator Query: ", orchestrator_query)

# Run

start_time = datetime.now()
print("🚀 Running @", start_time.strftime("%Y-%m-%d %H:%M:%S"))

result = orchestrator.invoke(
    {"messages": [{"role": "user", "content": orchestrator_query}]}
)

print(result)


# The reranked home items are sorted alphabetically as follows:\n\n- Ceramic coffee mug\n- Chunky gold hoop earrings\n- High-waisted wide-leg trousers\n- Leather crossbody bag\n- Linen table runner\n- Minimalist floor lamp\n- Oversized denim jacket\n- Ribbed knit sweater\n- Scented soy candle\n- Velvet accent pillow'