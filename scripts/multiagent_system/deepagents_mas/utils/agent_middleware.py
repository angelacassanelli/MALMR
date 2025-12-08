from langchain_core.messages import ToolMessage
from langchain.agents.middleware import AgentMiddleware
from deepagents.middleware.subagents import SubAgentMiddleware
from langgraph.types import Command
from scripts.multiagent_system.deepagents_mas.utils.agent_state import MASState

class MASMiddleware(AgentMiddleware):
    state_schema = MASState
    
    def __init__(self, agent_name, is_subagent: bool = False, ):
        self.agent_name = agent_name
        self.is_subagent = is_subagent
    
    def before_agent(self, state):
        n_msgs = len(state.get("messages", []))
        count = state.get("count", 0)
        in_subagent = state.get("in_subagent", False)
        print(f"\n⤵️ ENTERING AGENT {self.agent_name} | in_subagent: {in_subagent}, n_msgs: {n_msgs}, count: {count}")
        if self.is_subagent:
            return {"in_subagent": True}
        return None
    
    def after_agent(self, state):
        n_msgs = len(state.get("messages", []))
        count = state.get("count", 0)
        print(f"\n⤴️ EXITING AGENT {self.agent_name} | n_msgs: {n_msgs}, count: {count}")
        if self.is_subagent:
            return {"in_subagent": False}
        return None
    
    def wrap_tool_call(self, request, handler):
        state = request.state
        name = request.tool.name        
        count = state.get("count", 0)
        print(f"\n🛠️ TOOL {name} | n_msgs: {len(state.get('messages', []))}, count: {count}")
        tool_result = handler(request)
        if isinstance(tool_result, ToolMessage):
            return Command(update={"count": 1, "messages": [tool_result]})
        tool_result.update["count"] = 1
        return tool_result
    