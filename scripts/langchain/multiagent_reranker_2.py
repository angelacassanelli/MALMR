from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool

# Reranking Tool

@tool 
def rerank_items(items: list, category: str) -> dict:
    """
    Reranking Tool: sorts a list of items in alfabetical order.
    Return a dictionary with category and sorted list.    
    """
    ranked = sorted(items)
    return {"category": category, "ranked_items": ranked}

@tool 
def reverse_rerank_items(items: list, category: str) -> dict:
    """
    Reranking Tool: sorts a list of items in reverse alfabetical order.
    Return a dictionary with category and sorted list.    
    """
    ranked = sorted(items)
    return {"category": category, "ranked_items": ranked}

# Category agents

home_agent_prompt = (
    "You are a reranker of items of \"home\" category.\n"
    "Rerank the items alphabetically."
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON with keys \"home\" and \"ranked-items\"."
)

home_agent = create_agent(
    model=ChatOllama(model="qwen3:1.7b", temperature=0),
    tools=[rerank_items],
    system_prompt=home_agent_prompt,
)

fashion_agent_prompt = (
    "You are a reranker of items of \"fashion\" category.\n"
    "Rerank the items alphabetically."
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON with keys \"fashion\" and \"ranked-items\"."
)

fashion_agent = create_agent(
    model=ChatOllama(model="qwen3:1.7b", temperature=0),
    tools=[rerank_items],
    system_prompt=fashion_agent_prompt,
)

# Heuristic agents

heuristic_agent_prompt = (
    "You are a reranker of items of all categories.\n"
    "Rerank the items in inverse alphabetical order."
    "Use reverse_rerank_items to rerank the items in reverse alphabetical order."
    "Always return the reranked list as JSON with keys \"heuristic\" and \"ranked-items\"."
)

heuristic_agent = create_agent(
    model=ChatOllama(model="qwen3:1.7b", temperature=0),
    tools=[reverse_rerank_items],
    system_prompt=heuristic_agent_prompt,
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

@tool
def heuristic_rerank(request: str) -> str:
    """Rerank items of all categories.
    Use this when the user wants to rerank items belonging to \"heuristic\" category.
    Input: List of items to rerank.
    """
    result = heuristic_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result["messages"][-1].text


# Orchestrator

orchestrator_prompt = """
    You are the ORCHESTRATOR agent.
    Read the input list of items.
    Categorize each item as either 'home' or 'fashion'. If unsure, skip that item.
    Send all items to 'heuristic_rerank' tool.
    Send all the items of the same category to the corresponding tool ('home_rerank' or 'fashion_rerank').            
    Collect all the json responses from the tools.
    Extract each reranked list from each json response, corresponding to "ranked_items" key.
    Concatenate all reranked lists in a unique final list, with heuristic items firts, followed by home items 
    and finally fashion items. Items can appear multiple times if they were reranked by multiple agents.

    "Finally return a JSON object with keys:
    {
        "heuristic": [...],
        "fashion": [...],
        "home": [...],        
        "final_list": [...]
    }"
"""

orchestrator = create_agent(
    model=ChatOllama(model="qwen3:4b", temperature=0),
    system_prompt=orchestrator_prompt,
    # subagents=subagents,
    tools=[home_rerank, fashion_rerank, heuristic_rerank],
)

orchestrator_query = "Rerank the following items: skirt, glass, dish, skarf, hat, frigde."

for step in orchestrator.stream(
    {"messages": [{"role": "user", "content": orchestrator_query}]}
):
    for update in step.values():
        for message in update.get("messages", []):
            message.pretty_print()


# [] read orchestrator input items from file
# [] select item categories from mapping file