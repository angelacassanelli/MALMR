from langchain.agents import create_agent

def create_specialist_agents(agent_specs: dict, model, prompt_templates: dict, tool_map: dict):
    """
    Create specialist agents for categories or heuristics.

    Args:
        agent_specs (dict): mapping of agent name -> type ("category" or "heuristic")
        model: LLM/SLM model to use
        prompt_templates (dict): mapping of type -> prompt template
        tool_map (dict): mapping of type -> tool function

    Returns:
        dict: specialist agents
    """
    agents = {}
    for name, type_ in agent_specs.items():
        agent_name = f"{name}_agent"
        prompt = prompt_templates[type_].format(**{type_: name})
        agents[agent_name] = create_agent(
            model=model,
            tools=[tool_map[type_]],
            system_prompt=prompt,
            name=agent_name
        )
    return agents


def create_orchestrator_agent(model, system_prompt: str, tools: list, name: str = "orchestrator_agent"):
    """
    Create the orchestrator agent.

    Args:
        model: LLM model to use for the orchestrator.
        system_prompt (str): The system prompt describing orchestrator behavior.
        tools (list): List of tools (specialist agent wrappers) the orchestrator can call.
        name (str): Optional name for the orchestrator agent. Defaults to "orchestrator_agent".

    Returns:
        Agent: The orchestrator agent instance.
    """
    orchestrator = create_agent(
        model=model,
        system_prompt=system_prompt,
        tools=tools,
        name=name
    )
    return orchestrator
