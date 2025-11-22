import os
import warnings
import json

from datetime import datetime
from dotenv import load_dotenv
from IPython.display import Image, display
from typing import Annotated, Literal, NotRequired
from typing_extensions import TypedDict

from langchain.agents import create_agent, AgentState
from langgraph.types import Command
from langgraph.prebuilt import InjectedState
from langchain.chat_models import init_chat_model

from langchain_ollama import ChatOllama
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool, InjectedToolCallId

from deepagents import create_deep_agent

from scripts.langchain.academy.utils.utils import format_messages, show_prompt
from scripts.langchain.academy.utils.prompts import WRITE_TODOS_DESCRIPTION, TODO_USAGE_INSTRUCTIONS
from scripts.langchain.academy.utils.state import DeepAgentState, Todo
from scripts.langchain.academy.utils.todo_tools import read_todos, write_todos
from scripts.langchain.academy.utils.task_tool import _create_task_tool

from dotenv import load_dotenv


load_dotenv(os.path.join("..", ".env"), override=True)

warnings.filterwarnings(
    "ignore",
    message="LangSmith now uses UUID v7", 
    category=UserWarning,
)


llm = ChatOllama(model="qwen3:4b", temperature=0)
slm = ChatOllama(model="qwen3:1.7b", temperature=0)

@tool 
def rerank_items(items: list, category: str) -> dict:
    """
    Reranking Tool: sorts a list of items in alfabetical order.
    Return a dictionary with category and sorted list.    
    """
    ranked = sorted(items)
    return {"category": category, "ranked_items": ranked}

@tool
def dispatch_and_rerank(items: list, mapping_json: str) -> dict:
    """
    Smista gli items ai sub-agent basandosi su un JSON di mapping.
    Restituisce la lista finale dei ranked_items combinata.
    """
    import json
    mapping = json.loads(mapping_json)
    
    # Dividi gli item secondo il mapping
    home_items = [i for i in items if mapping.get(i) == "home"]
    fashion_items = [i for i in items if mapping.get(i) == "fashion"]

    # Chiama i sub-agent direttamente
    home_result = home_sub_agent["model"].invoke({
        "messages": [{"role": "user", "content": f"Rerank these items: {', '.join(home_items)}"}]
    })
    
    fashion_result = fashion_sub_agent["model"].invoke({
        "messages": [{"role": "user", "content": f"Rerank these items: {', '.join(fashion_items)}"}]
    })

    # Estrai i ranked_items dai risultati dei sub-agent
    final_home = home_result["messages"][-1]["content"]["ranked_items"]
    final_fashion = fashion_result["messages"][-1]["content"]["ranked_items"]

    # Combina e restituisci
    return {"final_reranked": final_home + final_fashion}


sub_agent_tools = [rerank_items]

home_agent_prompt = (
    "You are a reranker of items of \"home\" category.\n"
    "Use rerank_items tool to rerank the items alphabetically."
    "Always return the reranked list as JSON."
)

home_sub_agent = {
    "name": "home_sub_agent",
    "description": "Rerank items of 'home' category",
    "system_prompt": home_agent_prompt,
    "tools": sub_agent_tools,
    "model": slm
}

fashion_agent_prompt = (
    "You are a reranker of items of \"fashion\" category.\n"
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON."
)

fashion_sub_agent = {
    "name": "fashion_sub_agent",
    "description": "Rerank items of 'fashion' category",
    "system_prompt": fashion_agent_prompt,
    "tools": sub_agent_tools,
    "model": slm
}

orchestrator_prompt = """
    You are the ORCHESTRATOR agent.
    Read the input list of items.
    Read the Json mapping of items-categories and use it to categorize each item.    
    Use 'dispatch_and_rerank' tool to rerank items by category.
    Collect all the json responses from the sub-agents.
    Extract each reranked list from each json response, corresponding to "ranked_items" key.
    Combine all reranked lists in a final list, concatenating items of 'home' category 
    followed by items of 'fashion' category.
    Return the final combined reranked list as a simple list of items.
"""

show_prompt(orchestrator_prompt)

orchestrator = create_deep_agent(
    model=llm,
    system_prompt=orchestrator_prompt,
    subagents=[home_sub_agent, fashion_sub_agent],
    tools=[dispatch_and_rerank]
)

with open("scripts/langchain/data/items-10.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

items_str = ", ".join(items_list)

with open("scripts/langchain/data/item_category_mapping.json", "r") as f:
    category_mapping = json.load(f)

mapping_str = json.dumps(category_mapping)

orchestrator_query = f"""Rerank the following items: {items_str}. 
Use the following category mapping to categorize items: {mapping_str}."""

show_prompt(orchestrator_query)

result = orchestrator.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": orchestrator_query
            }
        ],
    }
)

format_messages(result["messages"])


