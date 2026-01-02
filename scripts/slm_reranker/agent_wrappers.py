import json
from langchain.tools import tool

def create_agent_wrappers(specialist_agents: dict) -> list:
    """
    Wrap each specialist agent as a LangChain tool.

    Args:
        specialist_agents (dict): mapping of agent_name -> agent instance

    Returns:
        list: list of tool-wrapped specialist agents
    """
    specialist_tools = []

    for agent_name, agent in specialist_agents.items():
        tool_name = f"{agent_name}_wrapper"

        def make_tool(agent, agent_name=agent_name, tool_name=tool_name):
            @tool(name_or_callable=tool_name)
            def _tool(request: str) -> str:
                """Wrapper tool to invoke the specialist agent."""
                if isinstance(request, list):
                    request = ", ".join(request)
                elif isinstance(request, dict):
                    request = json.dumps(request, ensure_ascii=False)

                try:
                    print(f"\n🤖 Invoking {agent_name} with request: {request}")
                    result = agent.invoke({
                        "messages": [{"role": "user", "content": request}]
                    })
                    return result["messages"][-1].text
                except Exception as e:
                    return f"\n❌ Error invoking {agent.name}: {e}"

            return _tool

        t = make_tool(agent)
        t.__name__ = tool_name
        print(f"✅ Wrapper Tool created: {tool_name}")
        specialist_tools.append(t)

    return specialist_tools
