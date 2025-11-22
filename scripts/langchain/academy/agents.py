import os
import warnings
import json
from dotenv import load_dotenv
from IPython.display import Image, display
from typing import Annotated, List, Literal, Union
from langchain.agents import create_agent 
from langchain.chat_models import init_chat_model
from langgraph.prebuilt import InjectedState
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.types import Command
from scripts.langchain.academy.utils.utils import format_messages

warnings.filterwarnings(
    "ignore",
    message="LangSmith now uses UUID v7", 
    category=UserWarning,
)

load_dotenv(os.path.join("..", ".env"), override=True)

# automatically reload all modules before executing new code. The captures changes in local packages.
# %load_ext autoreload
# %autoreload 2

@tool 
def rerank_items(items: list, category: str) -> dict:
    """
    Reranking Tool: sorts a list of items in alfabetical order.
    Return a dictionary with category and sorted list.    
    """
    ranked = sorted(items)
    return {"category": category, "ranked_items": ranked}

# Create agent using create_agent directly
orchestrator_prompt = """
    You are the ORCHESTRATOR agent.
    Read the input list of items.
    Read the Json mapping of items-categories and use it to categorize each item.
    Group the items by category.
"""

model = ChatOllama(model="qwen3:4b", temperature=0)
tools = [rerank_items]

# Create agent
orchestrator = create_agent(
    model=model,
    system_prompt=orchestrator_prompt,
    tools=tools,
    #state_schema=AgentState,  # default
).with_config({"recursion_limit": 20}) 

# Show the agent
save_dir = "scripts/langchain/academy/imgs"
os.makedirs(save_dir, exist_ok=True)
file_name = "orchestrator_graph.png"
file_path = os.path.join(save_dir, file_name)
graph_png = orchestrator.get_graph(xray=True).draw_mermaid_png()
with open(file_path, "wb") as f:
    f.write(graph_png)

print(f"Graph saved in {file_path}")

# create_react_agent returns a compiled graph
type(orchestrator)

with open("scripts/langchain/data/items-10.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

items_str = ", ".join(items_list)

with open("scripts/langchain/data/item_category_mapping.json", "r") as f:
    category_mapping = json.load(f)

mapping_str = json.dumps(category_mapping)

orchestrator_query = f"""Rerank the following items: {items_str}. 
Use the following category mapping to categorize items: {mapping_str}."""

# Example usage
result1 = orchestrator.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": orchestrator_query,
            }
        ],
    }
)

format_messages(result1["messages"])

