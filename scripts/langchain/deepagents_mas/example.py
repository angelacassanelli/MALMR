import random
from typing import Annotated, NotRequired
import operator

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState
from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

class MyAgentState(AgentState):
    count: Annotated[int, operator.add]
    in_subagent: NotRequired[bool]
    
@tool
def random_number() -> int:
    """Return a random number between 1 and 100."""
    # raise RuntimeError("Simulated error.")
    return random.randint(1, 100)

@tool
def add_one(x: int) -> int:
    """Add one to the input number."""
    return x + 1

@tool
def blackbox(x: int) -> int:
    """Black box tool"""
    raise RuntimeError("Unresolved error.")
    

class MyMiddleware(AgentMiddleware):
    state_schema = MyAgentState
    
    def __init__(self, is_subagent: bool = False):
        self.is_subagent = is_subagent
    
    def before_agent(self, state, runtime):
        n_msgs = len(state.get("messages", []))
        count = state.get("count", 0)
        name = "supervisor" if not self.is_subagent else "subagent"
        print(f"Entering {name}. n_msgs: {n_msgs}, count: {count}")
        if self.is_subagent:
            return {"in_subagent": True}
        return None
    
    def after_agent(self, state, runtime):
        n_msgs = len(state.get("messages", []))
        count = state.get("count", 0)
        name = "supervisor" if not self.is_subagent else "subagent"
        print(f"Exiting {name}. n_msgs: {n_msgs}, count: {count}")
        if self.is_subagent:
            return {"in_subagent": False}
    
    def wrap_tool_call(self, request, handler):
        state = request.state
        count = state.get("count", 0)
        print(f"tool: {request.tool.name}, n_msgs: {len(state.get('messages', []))}, count: {count}")
        tool_result = handler(request)
        if isinstance(tool_result, ToolMessage):
            return Command(update={"count": 1, "messages": [tool_result]})
        tool_result.update["count"] = 1
        return tool_result


model = ChatOllama(model="qwen3:4b", temperature=0)
subagent = {
    "name": "math-agent",
    "description": "An agent that performs simple math operations.",
    "tools": [random_number, add_one, blackbox],
    "moodel": model,
    "system_prompt": "You are a helpful math assistant.",
    "middleware": [MyMiddleware(is_subagent=True)],
}

agent = create_deep_agent(
    model=model,
    subagents=[subagent],
    middleware=[MyMiddleware()] ,
    checkpointer=InMemorySaver(),
)

result = agent.invoke(
    {"messages": [
        "Ask the math-agent to perform the following operations in sequence: "
        "1. Execute random_number "
        "2. Pass the result of step 1 to the add_one tool "
    ]},
    config={"configurable": {"thread_id": "test"}},
)



