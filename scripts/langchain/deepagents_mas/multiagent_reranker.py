from langchain_ollama import ChatOllama
from langchain.tools import tool
from deepagents import create_deep_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState
from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from scripts.langchain.academy.utils.utils import format_messages, show_prompt
from typing import Annotated, NotRequired
from datetime import datetime
import operator
import json

start_time = datetime.now()
print("🚀 Running @", start_time.strftime("%Y-%m-%d %H:%M:%S"))

class MyAgentState(AgentState):
    count: Annotated[int, operator.add]
    in_subagent: Annotated[bool, operator.add]  

class MyMiddleware(AgentMiddleware):
    state_schema = MyAgentState
    
    def __init__(self, agent_name, is_subagent: bool = False, ):
        self.agent_name = agent_name
        self.is_subagent = is_subagent
    
    def before_agent(self, state):
        n_msgs = len(state.get("messages", []))
        count = state.get("count", 0)
        in_subagent = state.get("in_subagent", False)
        print(f"Entering agent {self.agent_name}. n_msgs: {n_msgs}, count: {count}, in_subagent: {in_subagent}")
        if self.is_subagent:
            return {"in_subagent": True}
        return None
    
    def after_agent(self, state):
        n_msgs = len(state.get("messages", []))
        count = state.get("count", 0)
        print(f"Exiting agent {self.agent_name}. n_msgs: {n_msgs}, count: {count}")
        if self.is_subagent:
            return {"in_subagent": False}
        return None
    
    def wrap_tool_call(self, request, handler):
        state = request.state
        name = request.tool.name        
        count = state.get("count", 0)
        print(f"tool name: {name}, n_msgs: {len(state.get('messages', []))}, count: {count}")
        tool_result = handler(request)
        if isinstance(tool_result, ToolMessage):
            return Command(update={"count": 1, "messages": [tool_result]})
        tool_result.update["count"] = 1
        return tool_result
    
# Models
llm = ChatOllama(model="qwen3:8b", temperature=0)
slm = ChatOllama(model="qwen3:1.7b", temperature=0)

# Tools 
@tool
def rerank_items(items: list[str], category: str) -> list[str]:
    """
    Reranking Tool: sorts a list of items in alfabetical order.
    Return the sorted list.    
    """
    ranked = sorted(items)
    return ranked
    # return {"category": category, "ranked_items": ranked}

# Category agents
home_agent_prompt = (
    "You are a reranker of items of \"home\" category.\n"
    "Rerank the items alphabetically."
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON."
)

home_sub_agent = {
    "name": "home_sub_agent",
    "description": "Rerank items of 'home' category",
    "system_prompt": home_agent_prompt,
    "tools": [rerank_items],
    "model": slm,
    # "middleware": [MyMiddleware(agent_name="home_sub_agent", is_subagent=True)],
}

fashion_agent_prompt = (
    "You are a reranker of items of \"fashion\" category.\n"
    "Rerank the items alphabetically."
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON."
)

fashion_sub_agent = {
    "name": "fashion_sub_agent",
    "description": "Rerank items of 'fashion' category",
    "system_prompt": fashion_agent_prompt,
    "tools": [rerank_items],
    "model": slm,
    # "middleware": [MyMiddleware(agent_name="fashion_sub_agent", is_subagent=True)],
}

# Orchestrator agent
orchestrator_prompt = ("You are the supervisor agent.")

orchestrator = create_deep_agent(
    model=llm,
    system_prompt=orchestrator_prompt,    
    subagents=[home_sub_agent, fashion_sub_agent],
    # middleware=[MyMiddleware(agent_name="orchestrator")],
    checkpointer=InMemorySaver(),
)

# Query
with open("scripts/langchain/data/items-10.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

with open("scripts/langchain/data/item_category_mapping.json", "r") as f:
    category_mapping = json.load(f)

items_str = ", ".join(items_list)
category_mapping_str = json.dumps(category_mapping)

orchestrator_query = f"""
Perform the following operations in sequence:
    1. Read the following items: {items_str} 
    2. Extract only the items of the 'home' category, using the following Json mapping: {category_mapping_str}.
    3. Call the home_sub_agent to rerank the list of items of the 'home' category, using the rerank_items tool.
    4. Extract only the items of the 'fashion' category, using the following Json mapping of items-categories: {category_mapping_str}.
    5. Call the fashion_sub_agent to rerank the list of items of the 'fashion' category, using the rerank_items tool.
"""                    

show_prompt(orchestrator_query)

# Invoke orchestrator
result = orchestrator.invoke(
    {"messages": [
        {
            "role": "user",
            "content": orchestrator_query
        }
    ]},
    config={"configurable": {"thread_id": "test"}},
)

format_messages(result["messages"])