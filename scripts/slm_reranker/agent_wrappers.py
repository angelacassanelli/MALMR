import json
import time
from requests.exceptions import ReadTimeout, ConnectionError, SSLError, ChunkedEncodingError
from huggingface_hub.utils import HfHubHTTPError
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

                max_request_retries = 10
                base_backoff_s = 30
                backoff_s = base_backoff_s

                for request_attempt in range(1, max_request_retries + 1):
                    try:
                        print(f"🤖 Invoking {agent_name} with request: {request}")
                        result = agent.invoke({
                            "messages": [{"role": "user", "content": request}]
                        })
                        return result["messages"][-1].text
                    except (ReadTimeout, TimeoutError, ConnectionError, SSLError, ChunkedEncodingError, HfHubHTTPError) as e:
                        status = getattr(e, "response", None)
                        status_code = getattr(status, "status_code", None)
                        is_server_error = status_code is not None and 500 <= status_code < 600
                        is_timeout = isinstance(e, (ReadTimeout, TimeoutError))
                        is_network = isinstance(e, (ConnectionError, SSLError, ChunkedEncodingError))
                        if not is_timeout and not is_server_error and not is_network:
                            return f"\n❌ Error invoking {agent_name}: {e}"
                        if request_attempt >= max_request_retries:
                            return f"\n❌ Request error invoking {agent_name} after {max_request_retries} attempts: {type(e).__name__}: {e}"
                        print(
                            f"⚠️ Request error invoking {agent_name} (attempt {request_attempt}/{max_request_retries}): "
                            f"{type(e).__name__}. Retrying in {backoff_s}s..."
                        )
                        time.sleep(backoff_s)
                        backoff_s *= 2

            return _tool

        t = make_tool(agent)
        t.__name__ = tool_name
        specialist_tools.append(t)

    return specialist_tools
