import json

with open("scripts/langchain/data/items-10.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

with open("scripts/langchain/data/item_category_mapping.json", "r") as f:
    category_mapping = json.load(f)

items_str = ", ".join(items_list)
category_mapping_str = json.dumps(category_mapping)

### prompts ###

home_agent_prompt = (
    "You are a reranker of items of \"home\" category.\n"
    "Rerank the items alphabetically."
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON."
)

fashion_agent_prompt = (
    "You are a reranker of items of \"fashion\" category.\n"
    "Rerank the items alphabetically."
    "Use rerank_items to rerank the items alphabetically."
    "Always return the reranked list as JSON."
)

orchestrator_prompt = ("You are the supervisor agent.")

orchestrator_query_old = f"""
Perform the following operations in sequence:
    1. Read the following items: {items_str} 
    2. Extract only the items of the 'home' category, using the following Json mapping: {category_mapping_str}.
    3. Call the \"home_agent\" to rerank the list of items of the \"home\" category, using the \"rerank_items\" tool.
    4. Extract only the items of the 'fashion' category, using the following Json mapping: {category_mapping_str}.
    5. Call the \"fashion_agent\" to rerank the list of items of the \"fashion\" category, using the \"rerank_items\" tool.
"""     


orchestrator_query = f"""
Perform the following operations in sequence:
    1. Read the following items: {items_str} 
    2. Extract only the items of the 'home' category, using the following Json mapping: {category_mapping_str}.
    3. Call the \"home_agent\" to rerank the list of items of the \"home\" category, using the \"rerank_items\" tool.
    4. Extract only the items of the 'fashion' category, using the following Json mapping: {category_mapping_str}.
    5. Call the \"fashion_agent\" to rerank the list of items of the \"fashion\" category, using the \"rerank_items\" tool.
"""     