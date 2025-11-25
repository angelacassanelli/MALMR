import json
import operator
import pathlib
from datetime import datetime
from typing import Literal
from typing_extensions import TypedDict, Annotated
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import HumanMessage, SystemMessage, ToolMessage, AnyMessage
from langgraph.graph import StateGraph, START, END


# Load input data
with open("scripts/langchain/data/items-10.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

items_str = ", ".join(items_list)

with open("scripts/langchain/data/item_category_mapping.json", "r") as f:
    category_mapping = json.load(f)

mapping_str = json.dumps(category_mapping)

query = f"Rerank the following items: {items_str}. Use the following category mapping: {mapping_str}"


# Prompts
orchestrator_prompt = """
You are the ORCHESTRATOR agent.
Categorize input items and send each category to the corresponding rerank tool.
Collect all results and concatenate them in a final list, containing first 'home' items then 'fashion' items.
"""

# home_agent_prompt = """
#     "You are a reranker of items of \"home\" category.\n"
#     "Rerank the items alphabetically.\n"
#     "Use rerank_items tool and return JSON with 'ranked_items'."
# """

# fashion_agent_prompt = """
#     "You are a reranker of items of \"fashion\" category.\n"
#     "Rerank the items alphabetically.\n"
#     "Use rerank_items tool and return JSON with 'ranked_items'."
# """

# Models
llm = ChatOllama(model="qwen3:4b", temperature=0)
slm = ChatOllama(model="qwen3:1.7b", temperature=0)


# Define Message State
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int

# ============================
# Define Reranking Tool
# ============================

@tool
def rerank_items(items: list, category: str) -> dict:
    """
    Reranking Tool: sorts a list of items alphabetically.
    Arguments:
        - items: list of item strings to rerank
        - category: category of the items
    Returns a dictionary with category and sorted list.
    """
    ranked = sorted(items)
    return {"category": category, "ranked_items": ranked}

# Augment the LLM with tools
tools = [rerank_items]
tools_by_name = {tool.name: tool for tool in tools}
llm_with_tools = llm.bind_tools(tools)


# Subagents wrapped as Tools
def tool_node(state: dict):
    """
    Rerank items of 'home' category.
    Arguments:
        - request: input string containing items to rerank
    Returns the reranked items as a string.
    """
    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}

def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """Decide if we should continue the loop or stop based upon whether the LLM made a tool call"""

    messages = state["messages"]
    last_message = messages[-1]

    # If the LLM makes a tool call, then perform an action
    if last_message.tool_calls:
        return "tool_node"

    # Otherwise, we stop (reply to the user)
    return END

# Orchestrator Function
def llm_call(state: dict):
    """
    Supervisor function to orchestrate reranking.
    Arguments:
        - query: input string containing items to rerank
    """

    return {
        "messages": [llm_with_tools.invoke([SystemMessage(content=orchestrator_prompt)]+ state["messages"])],
        "llm_calls": state.get('llm_calls', 0) + 1
    }


# Build Graph (Star topology)

graph = StateGraph(MessagesState)

graph.add_node("llm_call", llm_call)
graph.add_node("tool_node", tool_node)


graph.add_edge(START, "llm_call")
graph.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
graph.add_edge("tool_node", "llm_call")

# Run Graph

start_time = datetime.now()
print("🚀 Running @", start_time.strftime("%Y-%m-%d %H:%M:%S"))

agent = graph.compile()

# genera il PNG (bytes)
png_bytes = agent.get_graph(xray=True).draw_mermaid_png()

# salva su file
output_path = pathlib.Path("scripts/langraph/langraph_mas/imgs/quickstart.png")
output_path.write_bytes(png_bytes)

messages = agent.invoke({"messages": [HumanMessage(content=query)]})
for m in messages["messages"]:
    m.pretty_print()
