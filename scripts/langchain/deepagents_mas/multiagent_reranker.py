from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from deepagents import create_deep_agent
from scripts.langchain.deepagents_mas.utils.tools import rerank_items, split_items, merge_reranked_lists
from scripts.langchain.deepagents_mas.utils.prompts import home_agent_prompt, fashion_agent_prompt, orchestrator_prompt, orchestrator_query
from scripts.langchain.deepagents_mas.utils.agent_middleware import MASMiddleware
from scripts.langchain.academy.utils.utils import format_messages, show_prompt
from datetime import datetime


llm = ChatOllama(model="qwen3:8b", temperature=0)
slm = ChatOllama(model="qwen3:4b", temperature=0)

home_agent_name = "home_agent"
home_agent_description = "Alphabetical reranker for home category"

fashion_agent_name = "fashion_agent"
fashion_agent_description = "Alphabetical reranker for fashion category"

orchestrator_agent_name = "orchestrator_agent"

home_agent = {
    "name": home_agent_name,
    "description": home_agent_description,
    "system_prompt": home_agent_prompt,
    "tools": [rerank_items],
    "model": slm,
    "middleware": [MASMiddleware(agent_name=home_agent_name, is_subagent=True)],
}

fashion_agent = {
    "name": fashion_agent_name,
    "description": home_agent_description,
    "system_prompt": fashion_agent_prompt,
    "tools": [rerank_items],
    "model": slm,
    "middleware": [MASMiddleware(agent_name=fashion_agent_name, is_subagent=True)],
}

orchestrator_agent = create_deep_agent(
    model=llm,
    system_prompt=orchestrator_prompt,    
    subagents=[home_agent, fashion_agent],
    tools=[split_items, merge_reranked_lists, rerank_items],
    middleware=[MASMiddleware(agent_name=orchestrator_agent_name)],
    checkpointer=InMemorySaver(),
)  

### Invoke orchestrator ###

print("🚀 Running @", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
show_prompt(orchestrator_prompt)

result = orchestrator_agent.invoke(
    {"messages": [
        {
            "role": "user",
            "content": orchestrator_query
        }
    ]},
    config={"configurable": {"thread_id": "test"}},
)

format_messages(result["messages"])